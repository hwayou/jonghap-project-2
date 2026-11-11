import json
from pathlib import Path

import pytest

from dilemma_zone.contracts import (
    DetectionRef,
    DrivingContextDTO,
    ImageFrameDTO,
    ImuBatchDTO,
    InputIssue,
    IssueCode,
    ModelResultMeta,
    MotionEstimateDTO,
    NormalizedBoundingBox,
    RecordMeta,
    ResultStatus,
    ScalarEstimate,
    StopLineDetection,
    StopLineResultDTO,
    TrafficLightResultDTO,
)
from examples.input_contracts import InputDTO, build_examples, example_jsonl


def record_meta(dto: InputDTO) -> RecordMeta:
    if isinstance(dto, (TrafficLightResultDTO, StopLineResultDTO)):
        return dto.meta.record
    return dto.meta


def test_replay_references_resolve_to_exact_source_frames_and_candidates() -> None:
    records: dict[str, InputDTO] = {}
    for _, dto in build_examples():
        record = record_meta(dto)
        assert record.record_id not in records
        records[record.record_id] = dto

    for _, dto in build_examples():
        if isinstance(dto, (TrafficLightResultDTO, StopLineResultDTO)):
            source = records[dto.meta.source_record_ids[0]]
            assert isinstance(source, ImageFrameDTO)
            assert source.frame == dto.meta.frame
        if isinstance(dto, MotionEstimateDTO):
            assert all(record_id in records for record_id in dto.source_record_ids)

        refs: tuple[DetectionRef | None, ...] = ()
        if isinstance(dto, DrivingContextDTO):
            refs = (dto.traffic_light, dto.stop_line)
        elif isinstance(dto, MotionEstimateDTO):
            refs = (dto.stop_line,)
        for ref in refs:
            if ref is not None:
                result = records[ref.result_record_id]
                assert isinstance(result, (TrafficLightResultDTO, StopLineResultDTO))
                assert any(
                    candidate.detection_id == ref.detection_id for candidate in result.detections
                )


def test_independent_model_completion_keeps_the_original_capture_time() -> None:
    results = [
        dto
        for _, dto in build_examples()
        if isinstance(dto, (TrafficLightResultDTO, StopLineResultDTO))
        and dto.meta.frame.frame_id == "rgb-000042"
    ]
    assert len(results) == 2
    assert results[0].meta.record.published_at != results[1].meta.record.published_at
    assert results[0].meta.frame == results[1].meta.frame
    capture = results[0].meta.frame.time.aligned_at
    assert capture is not None
    assert all(capture.ns < result.meta.record.published_at.ns for result in results)


def test_jsonl_preserves_distinct_imu_cadences_and_source_clock() -> None:
    events = [json.loads(line) for line in example_jsonl().splitlines()]
    imu = next(event["payload"] for event in events if event["type"] == "imu_batch")
    assert len(imu["acceleration_samples"]) != len(imu["gyroscope_samples"])
    for field in ("acceleration_samples", "gyroscope_samples"):
        stamps = [sample["time"]["source_at"]["ns"] for sample in imu[field]]
        assert stamps == sorted(stamps)
        for sample in imu[field]:
            assert (
                sample["time"]["source_at"]["clock_id"] != sample["time"]["aligned_at"]["clock_id"]
            )
            assert sample["time"]["received_at"] != sample["time"]["aligned_at"]


def test_no_candidates_and_execution_failure_remain_distinct_in_replay() -> None:
    empty_results = [
        dto
        for _, dto in build_examples()
        if isinstance(dto, (TrafficLightResultDTO, StopLineResultDTO)) and not dto.detections
    ]
    assert {dto.meta.status for dto in empty_results} == {ResultStatus.OK, ResultStatus.ERROR}
    assert all(dto.meta.issues for dto in empty_results if dto.meta.status == ResultStatus.ERROR)


def test_zero_speed_and_missing_distance_remain_distinct_in_jsonl() -> None:
    events = [json.loads(line) for line in example_jsonl().splitlines()]
    motion = [event["payload"] for event in events if event["type"] == "motion_estimate"][-1]
    assert motion["speed_mps"]["value"] == 0.0
    assert motion["distance_to_stop_line_m"]["value"] is None
    assert motion["distance_to_stop_line_m"]["issues"]


@pytest.mark.parametrize(
    ("x_min", "y_min", "x_max", "y_max"),
    [
        (-0.1, 0.0, 0.5, 0.5),
        (0.0, 0.0, 1.1, 0.5),
        (0.5, 0.0, 0.5, 0.5),
        (float("nan"), 0.0, 0.5, 0.5),
    ],
)
def test_reject_invalid_original_image_boxes(
    x_min: float, y_min: float, x_max: float, y_max: float
) -> None:
    with pytest.raises(ValueError):
        NormalizedBoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


def test_missing_estimate_requires_reason_and_differs_from_zero() -> None:
    with pytest.raises(ValueError, match="reason"):
        ScalarEstimate(value=None)
    missing = ScalarEstimate(
        value=None, issues=(InputIssue(code=IssueCode.NOT_ESTIMATED, detail="미추정"),)
    )
    assert missing != ScalarEstimate(value=0.0)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_estimates_cannot_enter_jsonl(value: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        ScalarEstimate(value=value)


def test_stop_line_requires_image_geometry_without_assuming_distance() -> None:
    with pytest.raises(ValueError, match="box or a polyline"):
        StopLineDetection(detection_id="line", confidence=None, bbox=None)


def test_failed_model_output_cannot_publish_successful_detections() -> None:
    valid = next(dto for _, dto in build_examples() if isinstance(dto, StopLineResultDTO))
    failure = ModelResultMeta(
        record=valid.meta.record,
        frame=valid.meta.frame,
        source_record_ids=valid.meta.source_record_ids,
        status=ResultStatus.ERROR,
        issues=(InputIssue(code=IssueCode.MODEL_FAILED, detail="실행 실패"),),
    )
    with pytest.raises(ValueError, match="cannot contain detections"):
        StopLineResultDTO(meta=failure, detections=valid.detections)


def test_checked_in_jsonl_is_reproducible_and_all_examples_are_synthetic() -> None:
    path = Path(__file__).resolve().parents[1] / "examples" / "input-contracts.jsonl"
    assert path.read_text(encoding="utf-8") == example_jsonl()
    assert all(record_meta(dto).producer.origin == "synthetic" for _, dto in build_examples())
    assert any(isinstance(dto, ImuBatchDTO) for _, dto in build_examples())
