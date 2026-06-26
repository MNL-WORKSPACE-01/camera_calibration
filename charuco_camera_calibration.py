
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


# ============================================================
# 0. 사용자 설정
# ============================================================

# Windows에서는 먼저 0으로 테스트한다.
# 다른 웹캠이 같이 연결돼 있으면 1, 2로 바꾼다.
CAMERA_INDEX = 1

# 내부 파라미터는 이 해상도 전용이다.
# 이후 밸브 추적 / ArUco pose 추정도 반드시 같은 해상도로 실행한다.
REQUEST_WIDTH = 1280
REQUEST_HEIGHT = 720
REQUEST_FPS = 30

# 실제 출력 보드 사양 (사용자 실측):
#   8 x 11 = 체스보드 사각형 수
#   square length = 20 mm
#   marker length = 15 mm
#
# 이 값은 "한 칸 전체 길이"와 "검은 ArUco 마커 변 길이"다.
# 출력물을 다시 확대/축소하지 않았고 실제 자 측정값도 이와 같다면 그대로 사용한다.
SQUARES_X = 11
SQUARES_Y = 8
SQUARE_LENGTH_M = 0.020
MARKER_LENGTH_M = 0.015

# OpenCV 4.6+에서는 짝수 차원의 ChArUco 보드 패턴이 이전 버전과 달라졌다.
# calibration.io 출력물과의 호환성을 위해 auto 모드에서 기본/legacy 패턴을
# 모두 시험한 뒤, 실제 ChArUco 코너를 검출하는 쪽을 자동 선택한다.
BOARD_PATTERN_MODE = "auto"  # "auto", "default", "legacy"

# 보드를 생성할 때 사용한 dictionary와 정확히 같아야 한다.
# 보드가 전혀 검출되지 않으면 가장 먼저 이 값부터 확인한다.
ARUCO_DICT_NAME = "DICT_4X4_50"

# 프레임 하나를 캡처하려면 이 개수 이상의 ChArUco 코너가 검출되어야 한다.
MIN_CHARUCO_CORNERS = 12

# 최소 25장, 권장 35~50장
MIN_CAPTURE_COUNT = 25

# 출력 폴더
OUTPUT_DIR = Path("camera_calibration_output")
OUTPUT_JSON = OUTPUT_DIR / "camera_intrinsics.json"
OUTPUT_NPZ = OUTPUT_DIR / "camera_intrinsics.npz"


# ============================================================
# 1. 공통 함수
# ============================================================

def require_aruco() -> None:
    if not hasattr(cv2, "aruco"):
        raise RuntimeError(
            "현재 OpenCV에 cv2.aruco 모듈이 없습니다.\n"
            "같은 Python 환경에서 다음을 실행하세요:\n"
            "  python -m pip install opencv-contrib-python\n"
            "주의: opencv-python 과 opencv-contrib-python을 동시에 설치하지 마세요."
        )


def make_dictionary(name: str):
    try:
        dictionary_id = getattr(cv2.aruco, name)
    except AttributeError as exc:
        raise ValueError(
            f"지원하지 않는 ArUco dictionary 이름: {name}\n"
            "예: DICT_4X4_50"
        ) from exc

    return cv2.aruco.getPredefinedDictionary(dictionary_id)


def open_camera() -> cv2.VideoCapture:
    # DirectShow는 Windows USB 웹캠에서 시작 지연을 줄이는 경우가 많다.
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(CAMERA_INDEX, backend)

    if not cap.isOpened():
        # 일부 카메라는 DirectShow 선택 시 열리지 않을 수 있어 기본 backend도 재시도한다.
        cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        raise RuntimeError(
            f"카메라 index={CAMERA_INDEX}를 열 수 없습니다. "
            "CAMERA_INDEX를 0, 1, 2 순서로 바꿔 확인하세요."
        )

    # MJPG가 지원되면 고해상도 USB 웹캠에서 프레임 처리 지연을 줄이는 데 도움이 된다.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQUEST_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQUEST_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, REQUEST_FPS)

    # 오래된 프레임이 누적되는 경우를 줄인다. 지원하지 않는 backend에서는 무시될 수 있다.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def per_view_reprojection_errors(
    object_points: List[np.ndarray],
    image_points: List[np.ndarray],
    rvecs: List[np.ndarray],
    tvecs: List[np.ndarray],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> List[float]:
    """각 캡처 프레임의 평균 reprojection error [pixel] 계산."""
    errors: List[float] = []

    for obj_pts, img_pts, rvec, tvec in zip(
        object_points, image_points, rvecs, tvecs
    ):
        projected, _ = cv2.projectPoints(
            obj_pts, rvec, tvec, camera_matrix, dist_coeffs
        )
        error_px = (
            cv2.norm(img_pts, projected, cv2.NORM_L2)
            / np.sqrt(len(projected))
        )
        errors.append(float(error_px))

    return errors


def calibrate_with_outlier_rejection(
    object_points: List[np.ndarray],
    image_points: List[np.ndarray],
    image_size: Tuple[int, int],
):
    """
    1차 calibration 후 너무 나쁜 프레임을 1회만 자동 제외하고 재계산한다.
    반환:
      rms, camera_matrix, dist_coeffs, rvecs, tvecs, final_errors, kept_indices
    """
    flags = 0

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
        flags=flags,
    )

    errors = per_view_reprojection_errors(
        object_points,
        image_points,
        rvecs,
        tvecs,
        camera_matrix,
        dist_coeffs,
    )

    # median + 3*MAD 기반 임계값.
    # 너무 관대해지는 것을 막기 위해 최소 기준은 0.8 px로 둔다.
    median_error = float(np.median(errors))
    mad = float(np.median(np.abs(np.asarray(errors) - median_error)))
    threshold = max(0.8, median_error + 3.0 * max(mad, 0.05))

    kept_indices = [i for i, err in enumerate(errors) if err <= threshold]

    # 너무 많은 프레임을 제거하거나, 제거할 것이 없으면 1차 결과 사용.
    enough_for_second_pass = len(kept_indices) >= MIN_CAPTURE_COUNT
    should_recalculate = (
        enough_for_second_pass and len(kept_indices) < len(object_points)
    )

    if not should_recalculate:
        return (
            rms,
            camera_matrix,
            dist_coeffs,
            rvecs,
            tvecs,
            errors,
            list(range(len(object_points))),
        )

    kept_object_points = [object_points[i] for i in kept_indices]
    kept_image_points = [image_points[i] for i in kept_indices]

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        kept_object_points,
        kept_image_points,
        image_size,
        None,
        None,
        flags=flags,
    )

    final_errors = per_view_reprojection_errors(
        kept_object_points,
        kept_image_points,
        rvecs,
        tvecs,
        camera_matrix,
        dist_coeffs,
    )

    return (
        rms,
        camera_matrix,
        dist_coeffs,
        rvecs,
        tvecs,
        final_errors,
        kept_indices,
    )


def save_calibration(
    image_size: Tuple[int, int],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    rms: float,
    view_errors: List[float],
    kept_indices: List[int],
    capture_count_before_filter: int,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    payload = {
        "image_width": int(image_size[0]),
        "image_height": int(image_size[1]),
        "camera_index": CAMERA_INDEX,
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeffs": dist_coeffs.reshape(-1).tolist(),
        "rms_reprojection_error_px": float(rms),
        "mean_view_reprojection_error_px": float(np.mean(view_errors)),
        "max_view_reprojection_error_px": float(np.max(view_errors)),
        "capture_count_before_outlier_filter": int(capture_count_before_filter),
        "capture_count_used": int(len(kept_indices)),
        "board": {
            "squares_x": SQUARES_X,
            "squares_y": SQUARES_Y,
            "square_length_m": SQUARE_LENGTH_M,
            "marker_length_m": MARKER_LENGTH_M,
            "aruco_dictionary": ARUCO_DICT_NAME,
        },
        "notes": (
            "Use this calibration only at the saved image resolution. "
            "If the camera resolution, digital zoom, or optics change, recalibrate."
        ),
    }

    with OUTPUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    np.savez(
        OUTPUT_NPZ,
        image_width=np.int32(image_size[0]),
        image_height=np.int32(image_size[1]),
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        rms_reprojection_error_px=np.float64(rms),
    )

    print("\n[SAVED]")
    print(f"  JSON: {OUTPUT_JSON.resolve()}")
    print(f"  NPZ : {OUTPUT_NPZ.resolve()}")


def draw_status(
    image: np.ndarray,
    corner_count: int,
    marker_count: int,
    capture_count: int,
    actual_size: Tuple[int, int],
    undistort_enabled: bool,
    pattern_label: str,
    default_count: int,
    legacy_count: int | None,
) -> None:
    pattern_debug = (
        f"Pattern: {pattern_label} | default={default_count}, legacy={legacy_count}"
        if legacy_count is not None
        else f"Pattern: {pattern_label} | corners={default_count}"
    )
    lines = [
        f"Resolution: {actual_size[0]}x{actual_size[1]}",
        f"Markers: {marker_count} | ChArUco corners: {corner_count} / min {MIN_CHARUCO_CORNERS}",
        pattern_debug,
        f"Captured views: {capture_count} / min {MIN_CAPTURE_COUNT}",
        "C: capture   K: calibrate+save   R: reset   U: undistort preview   Q: quit",
        f"Undistort preview: {'ON' if undistort_enabled else 'OFF'}",
    ]

    y = 28
    for line in lines:
        cv2.putText(
            image,
            line,
            (15, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        y += 28


# ============================================================
# 2. 메인
# ============================================================

def main() -> None:
    require_aruco()

    if MARKER_LENGTH_M >= SQUARE_LENGTH_M:
        raise ValueError(
            "MARKER_LENGTH_M은 SQUARE_LENGTH_M보다 작아야 합니다."
        )

    dictionary = make_dictionary(ARUCO_DICT_NAME)

    def create_board(legacy_pattern: bool):
        candidate = cv2.aruco.CharucoBoard(
            (SQUARES_X, SQUARES_Y),
            SQUARE_LENGTH_M,
            MARKER_LENGTH_M,
            dictionary,
        )
        if legacy_pattern:
            if not hasattr(candidate, "setLegacyPattern"):
                raise RuntimeError(
                    "현재 OpenCV는 setLegacyPattern을 지원하지 않습니다. "
                    "opencv-contrib-python을 최신 버전으로 업데이트하세요."
                )
            candidate.setLegacyPattern(True)
        return candidate

    board_default = create_board(False)
    board_legacy = create_board(True) if hasattr(board_default, "setLegacyPattern") else None

    detector_default = cv2.aruco.CharucoDetector(board_default)
    detector_legacy = (
        cv2.aruco.CharucoDetector(board_legacy) if board_legacy is not None else None
    )

    locked_pattern: str | None = (
        BOARD_PATTERN_MODE if BOARD_PATTERN_MODE in ("default", "legacy") else None
    )
    if locked_pattern == "legacy" and detector_legacy is None:
        raise RuntimeError("legacy 패턴을 지원하지 않는 OpenCV 버전입니다.")

    cap = open_camera()

    object_points: List[np.ndarray] = []
    image_points: List[np.ndarray] = []
    image_size: Tuple[int, int] | None = None

    calibrated_camera_matrix: np.ndarray | None = None
    calibrated_dist_coeffs: np.ndarray | None = None
    undistort_preview = False

    print("=" * 68)
    print("ChArUco camera intrinsic calibration")
    print("=" * 68)
    print("[CAPTURE]")
    print("  1. ChArUco 보드가 화면의 30~80%를 차지하도록 둡니다.")
    print("  2. 정면/좌우/상하/기울어진 자세를 충분히 섞습니다.")
    print("  3. 화면 네 모서리에서도 보드가 검출되게 촬영합니다.")
    print("  4. 비슷한 장면을 연속 저장하지 말고, 자세가 바뀔 때만 C를 누릅니다.")
    print("  5. 35~50장 캡처를 권장합니다.")
    print("  6. Markers는 보이는데 ChArUco corners=0이면 pattern 줄을 확인하세요.")
    print("     auto 모드가 default/legacy 중 유효한 쪽을 선택합니다.")
    print("=" * 68)

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("[WARN] 프레임을 읽지 못했습니다.")
                continue

            current_size = (frame.shape[1], frame.shape[0])
            if image_size is None:
                image_size = current_size
                print(
                    f"[CAMERA] actual stream: {image_size[0]}x{image_size[1]} "
                    f"(requested {REQUEST_WIDTH}x{REQUEST_HEIGHT})"
                )
            elif current_size != image_size:
                raise RuntimeError(
                    f"촬영 중 해상도가 바뀌었습니다: {image_size} -> {current_size}. "
                    "캘리브레이션을 중단합니다."
                )

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            result_default = detector_default.detectBoard(gray)
            result_legacy = (
                detector_legacy.detectBoard(gray) if detector_legacy is not None else None
            )

            def count_charuco(result) -> int:
                ids = result[1]
                return 0 if ids is None else int(len(ids))

            default_count = count_charuco(result_default)
            legacy_count = count_charuco(result_legacy) if result_legacy is not None else None

            if locked_pattern == "legacy":
                active_board = board_legacy
                active_result = result_legacy
                pattern_label = "legacy (locked)"
            elif locked_pattern == "default":
                active_board = board_default
                active_result = result_default
                pattern_label = "default (locked)"
            elif result_legacy is not None and legacy_count is not None and legacy_count > default_count:
                active_board = board_legacy
                active_result = result_legacy
                pattern_label = "legacy (auto candidate)"
            else:
                active_board = board_default
                active_result = result_default
                pattern_label = "default (auto candidate)"

            (
                charuco_corners,
                charuco_ids,
                marker_corners,
                marker_ids,
            ) = active_result

            vis = frame.copy()

            if marker_ids is not None and len(marker_ids) > 0:
                cv2.aruco.drawDetectedMarkers(vis, marker_corners, marker_ids)

            marker_count = 0 if marker_ids is None else int(len(marker_ids))
            corner_count = 0
            if charuco_ids is not None and len(charuco_ids) > 0:
                corner_count = len(charuco_ids)
                cv2.aruco.drawDetectedCornersCharuco(
                    vis, charuco_corners, charuco_ids, (0, 0, 255)
                )

            if (
                undistort_preview
                and calibrated_camera_matrix is not None
                and calibrated_dist_coeffs is not None
            ):
                vis = cv2.undistort(
                    vis, calibrated_camera_matrix, calibrated_dist_coeffs
                )

            draw_status(
                vis,
                corner_count,
                marker_count,
                len(object_points),
                current_size,
                undistort_preview,
                pattern_label,
                default_count,
                legacy_count,
            )
            cv2.imshow("ChArUco Camera Calibration", vis)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("r"):
                object_points.clear()
                image_points.clear()
                print("[RESET] 모든 캡처를 삭제했습니다.")
                continue

            if key == ord("u"):
                if calibrated_camera_matrix is None:
                    print("[INFO] 먼저 K로 calibration을 실행하세요.")
                else:
                    undistort_preview = not undistort_preview
                continue

            if key == ord("c"):
                if corner_count < MIN_CHARUCO_CORNERS:
                    print(
                        f"[SKIP] ChArUco corner가 부족합니다: "
                        f"{corner_count} < {MIN_CHARUCO_CORNERS}"
                    )
                    continue

                # 첫 유효 캡처에서 실제 출력 보드와 일치하는 패턴을 고정한다.
                # 이후에는 모든 프레임을 같은 board geometry로 처리해야 한다.
                if locked_pattern is None:
                    locked_pattern = (
                        "legacy" if active_board is board_legacy else "default"
                    )
                    print(f"[BOARD] pattern locked: {locked_pattern}")

                obj_pts, img_pts = active_board.matchImagePoints(
                    charuco_corners, charuco_ids
                )

                if len(obj_pts) < 4 or len(img_pts) < 4:
                    print("[SKIP] 3D-2D point matching 실패")
                    continue

                object_points.append(obj_pts.copy())
                image_points.append(img_pts.copy())
                print(
                    f"[CAPTURED] {len(object_points):02d} views | "
                    f"corners={corner_count}"
                )
                continue

            if key == ord("k"):
                if image_size is None:
                    print("[ERROR] image size를 알 수 없습니다.")
                    continue

                if len(object_points) < MIN_CAPTURE_COUNT:
                    print(
                        f"[SKIP] 최소 {MIN_CAPTURE_COUNT}장이 필요합니다. "
                        f"현재 {len(object_points)}장"
                    )
                    continue

                print("\n[CALIBRATING] ...")
                (
                    rms,
                    calibrated_camera_matrix,
                    calibrated_dist_coeffs,
                    _rvecs,
                    _tvecs,
                    view_errors,
                    kept_indices,
                ) = calibrate_with_outlier_rejection(
                    object_points,
                    image_points,
                    image_size,
                )

                save_calibration(
                    image_size=image_size,
                    camera_matrix=calibrated_camera_matrix,
                    dist_coeffs=calibrated_dist_coeffs,
                    rms=rms,
                    view_errors=view_errors,
                    kept_indices=kept_indices,
                    capture_count_before_filter=len(object_points),
                )

                print("\n[RESULT]")
                print("camera_matrix =")
                print(calibrated_camera_matrix)
                print("dist_coeffs =")
                print(calibrated_dist_coeffs.reshape(-1))
                print(f"RMS reprojection error: {rms:.4f} px")
                print(
                    "Mean / Max per-view error: "
                    f"{np.mean(view_errors):.4f} / {np.max(view_errors):.4f} px"
                )
                print(
                    f"Used captures after automatic outlier filtering: "
                    f"{len(kept_indices)} / {len(object_points)}"
                )

                if rms <= 0.5:
                    print("[JUDGEMENT] 매우 양호")
                elif rms <= 0.8:
                    print("[JUDGEMENT] 밸브 작업 프로토타입에 사용 가능")
                else:
                    print(
                        "[JUDGEMENT] 오차가 큽니다. "
                        "보드 평탄도, 초점, 인쇄 실제 크기, 다양한 기울기 촬영을 재확인하세요."
                    )

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
