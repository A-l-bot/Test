import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
import json
from pathlib import Path
import threading
import time

import cv2
import numpy as np


IMAGE_SIZE = (100, 100)
PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_DIR / "dataset"
DEFAULT_MODEL = PROJECT_DIR / "model.npz"
DEFAULT_USERS = Path("/home/group2/finger/users.json")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}

SERIAL_PORT = "/dev/ttyUSB0"
BAUDRATE = 57600
PIR_PIN = 21
LDR_PIN = 25
BLUE_PIN = 23
RELAY_PIN = 26
BUZZER_PIN = 17
GREEN_PIN = 27
RED_PIN = 22
BUTTON_PIN = 12

PIR_CONFIRM = 5
PIR_SAMPLE_GAP = 0.2
PIR_WARMUP_SECONDS = 10.0
ACCESS_SESSION_SECONDS = 30.0
UNLOCK_SECONDS = 3.0
BUZZER_ALARM_SECONDS = 1.5
MANUAL_BEEP_SECONDS = 0.15
POLL_INTERVAL = 0.02
DARK_IS_HIGH = True
ACTIVE_HIGH_RELAY = True
ACTIVE_HIGH_BUZZER = True


@dataclass(frozen=True)
class FaceModel:
    mean: np.ndarray
    components: np.ndarray
    labels: tuple[str, ...]
    centroids: np.ndarray
    threshold: float


def load_face_detector() -> cv2.CascadeClassifier:
    candidates = []
    if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
        candidates.append(
            Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        )
    candidates.extend([
        Path("/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"),
        Path("/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml"),
    ])

    for path in candidates:
        if path.is_file():
            detector = cv2.CascadeClassifier(str(path))
            if not detector.empty():
                return detector

    raise FileNotFoundError(
        "找不到 haarcascade_frontalface_default.xml；請檢查 OpenCV 安裝。"
    )


def detect_faces(
    detector: cv2.CascadeClassifier, frame: np.ndarray
) -> list[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    boxes = detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )
    return [tuple(int(value) for value in box) for box in boxes]


def preprocess_face(face: np.ndarray) -> np.ndarray:
    if face.ndim == 3:
        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    elif face.ndim == 2:
        gray = face
    else:
        raise ValueError(f"不支援嘅圖片格式：{face.shape}")

    gray = cv2.equalizeHist(gray)
    resized = cv2.resize(
        gray, (IMAGE_SIZE[1], IMAGE_SIZE[0]), interpolation=cv2.INTER_AREA
    )
    return resized.astype(np.float32) / 255.0


def load_model(path: Path) -> FaceModel:
    required = {"mean", "components", "labels", "centroids", "threshold"}
    with np.load(path, allow_pickle=False) as archive:
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"模型缺少資料：{', '.join(sorted(missing))}")

        mean = np.asarray(archive["mean"], dtype=np.float32)
        components = np.asarray(archive["components"], dtype=np.float32)
        labels = tuple(str(label) for label in archive["labels"].tolist())
        centroids = np.asarray(archive["centroids"], dtype=np.float32)
        threshold = float(np.asarray(archive["threshold"]).item())

    if mean.ndim != 1 or mean.size != IMAGE_SIZE[0] * IMAGE_SIZE[1]:
        raise ValueError("模型平均臉資料無效，請重新訓練。")
    if (
        components.ndim != 2
        or components.shape[0] != mean.size
        or components.shape[1] < 1
    ):
        raise ValueError("模型 PCA 資料無效，請重新訓練。")
    if (
        not labels
        or len(set(labels)) != len(labels)
        or centroids.shape != (len(labels), components.shape[1])
    ):
        raise ValueError("模型身份中心資料無效，請重新訓練。")
    if not (
        np.isfinite(mean).all()
        and np.isfinite(components).all()
        and np.isfinite(centroids).all()
        and np.isfinite(threshold)
    ) or threshold <= 0:
        raise ValueError("模型包含無效數值，請重新訓練。")

    return FaceModel(mean, components, labels, centroids, threshold)


def recognize_face(face: np.ndarray, model: FaceModel) -> tuple[str, float, bool]:
    vector = preprocess_face(face).reshape(-1)
    weights = (vector - model.mean) @ model.components
    distances = np.linalg.norm(model.centroids - weights, axis=1)
    best_index = int(np.argmin(distances))
    distance = float(distances[best_index])
    return model.labels[best_index], distance, distance <= model.threshold


def capture_faces(args: argparse.Namespace) -> None:
    name = (args.name or input("請輸入人名：")).strip()
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        raise SystemExit("人名不能空白或包含路徑符號。")

    output_dir = args.dataset / name
    output_dir.mkdir(parents=True, exist_ok=True)

    detector = load_face_detector()
    camera = cv2.VideoCapture(args.camera)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError("無法開啟 webcam，請檢查連接或 camera index。")

    saved_count = 0
    print("按 s 儲存人臉，按 q 結束。")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("無法讀取 webcam 畫面。")

            faces = detect_faces(detector, frame)
            face_crop = None

            if len(faces) == 1:
                x, y, width, height = faces[0]
                face_crop = frame[y:y + height, x:x + width].copy()
                cv2.rectangle(
                    frame, (x, y), (x + width, y + height), (0, 255, 0), 2
                )
                message = "One face - press s to save"
            elif len(faces) > 1:
                message = "Only one person should be in frame"
            else:
                message = "No face detected"

            cv2.putText(
                frame, message, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2
            )
            cv2.putText(
                frame, f"Saved: {saved_count} | s: save | q: quit", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )
            cv2.imshow("Face capture", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("s"):
                if face_crop is None:
                    print("未儲存：請確保畫面中只有一張人臉。")
                    continue

                filename = datetime.now().strftime("face_%Y%m%d_%H%M%S_%f.jpg")
                image_path = output_dir / filename

                if not cv2.imwrite(str(image_path), face_crop):
                    raise OSError(f"無法儲存圖片：{image_path}")

                saved_count += 1
                print(f"已儲存：{image_path}")

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"{name} 共拍攝 {saved_count} 張圖片。")


def read_dataset(dataset_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"找不到資料夾：{dataset_dir}")

    images = []
    labels = []
    person_dirs = sorted(path for path in dataset_dir.iterdir() if path.is_dir())

    if not person_dirs:
        raise ValueError("沒有找到人名資料夾，請先執行 capture。")

    for person_dir in person_dirs:
        image_paths = sorted(
            path for path in person_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )

        if len(image_paths) < 2:
            raise ValueError(f"{person_dir.name} 至少需要 2 張圖片。")

        for image_path in image_paths:
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"無法讀取圖片：{image_path}")

            images.append(preprocess_face(image).reshape(-1))
            labels.append(person_dir.name)

    return np.vstack(images), np.asarray(labels, dtype=str)


def estimate_threshold(
    weights: np.ndarray,
    labels: np.ndarray,
    class_labels: list[str],
    centroids: np.ndarray,
) -> float:
    within_distances = []

    # 用同一人的其他照片中心，計算留一法距離
    for index, label in enumerate(labels):
        same_person = weights[labels == label]
        other_center = (same_person.sum(axis=0) - weights[index]) / (
            len(same_person) - 1
        )
        within_distances.append(
            float(np.linalg.norm(weights[index] - other_center))
        )

    threshold = max(float(np.percentile(within_distances, 95)) * 1.25, 1e-6)

    # 不讓接受範圍超過兩個已登記人之間距離的一半
    if len(class_labels) > 1:
        closest_centers = min(
            float(np.linalg.norm(centroids[a] - centroids[b]))
            for a, b in combinations(range(len(class_labels)), 2)
        )
        threshold = min(threshold, closest_centers * 0.5)

    return max(threshold, 1e-6)


def train_pca(args: argparse.Namespace) -> None:
    if args.components < 1:
        raise SystemExit("--components 必須大於 0。")
    if args.threshold is not None and (
        not np.isfinite(args.threshold) or args.threshold <= 0
    ):
        raise SystemExit("--threshold 必須是大於 0 的數值。")

    samples, labels = read_dataset(args.dataset)

    mean = samples.mean(axis=0)
    centered = samples - mean

    # 每張人臉是一行；SVD 的右奇異向量就是 PCA 方向
    _, _, right_vectors = np.linalg.svd(centered, full_matrices=False)
    component_count = min(args.components, len(samples) - 1)
    components = right_vectors[:component_count].T.astype(np.float32)

    weights = (centered @ components).astype(np.float32)
    class_labels = sorted(set(labels.tolist()))
    centroids = np.vstack([
        weights[labels == label].mean(axis=0)
        for label in class_labels
    ]).astype(np.float32)

    threshold = (
        args.threshold
        if args.threshold is not None
        else estimate_threshold(weights, labels, class_labels, centroids)
    )

    args.model.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.model,
        mean=mean.astype(np.float32),
        components=components,
        labels=np.asarray(class_labels, dtype=str),
        centroids=centroids,
        threshold=np.asarray(threshold, dtype=np.float32),
    )

    print(f"已登記 {len(class_labels)} 人、{len(samples)} 張圖片。")
    print(f"PCA components: {component_count}")
    print(f"接受距離 threshold: {threshold:.6f}")
    print(f"模型已儲存：{args.model}")


def verify_login(args: argparse.Namespace) -> None:
    model = load_model(args.model)
    detector = load_face_detector()
    camera = cv2.VideoCapture(args.camera)
    led = None

    try:
        if not camera.isOpened():
            raise RuntimeError("無法開啟 webcam。")

        if not args.no_led:
            from gpiozero import LED

            led = LED(args.led_pin, initial_value=False)

        print("按 q 結束驗證。")

        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("無法讀取 webcam 畫面。")

            faces = detect_faces(detector, frame)
            accepted = False

            if len(faces) == 1:
                x, y, width, height = faces[0]
                face = frame[y:y + height, x:x + width]
                name, distance, accepted = recognize_face(face, model)

                if accepted:
                    status = f"ACCESS GRANTED: {name} ({distance:.3f})"
                    color = (0, 255, 0)
                else:
                    status = f"ACCESS DENIED ({distance:.3f})"
                    color = (0, 0, 255)

                cv2.rectangle(
                    frame, (x, y), (x + width, y + height), color, 2
                )

            elif len(faces) > 1:
                status = "ACCESS DENIED: multiple faces"
                color = (0, 165, 255)
            else:
                status = "No face detected"
                color = (255, 255, 255)

            if led is not None:
                if accepted:
                    led.on()
                else:
                    led.off()

            cv2.putText(
                frame, status, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )
            cv2.imshow("PCA face login", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()

        if led is not None:
            try:
                led.off()
            finally:
                led.close()


def connect_fingerprint(serial_port: str):
    try:
        import serial
        import adafruit_fingerprint
    except ImportError as exc:
        raise RuntimeError(
            "指紋功能需要安裝 pyserial 和 adafruit-circuitpython-fingerprint。"
        ) from exc

    uart = serial.Serial(serial_port, baudrate=BAUDRATE, timeout=1)
    try:
        finger = adafruit_fingerprint.Adafruit_Fingerprint(uart)
        if finger.read_templates() != adafruit_fingerprint.OK:
            raise RuntimeError(
                "偵測唔到 HLK-ZW101，請檢查 USB 埠號、TX/RX 交叉接線與 3.3V 供電。"
            )
    except Exception:
        uart.close()
        raise

    return uart, finger, adafruit_fingerprint


def load_users(json_path: Path) -> dict[str, str]:
    if not json_path.exists():
        return {}

    with json_path.open("r", encoding="utf-8") as file:
        users = json.load(file)
    if not isinstance(users, dict) or not all(
        isinstance(user_id, str) and isinstance(name, str)
        for user_id, name in users.items()
    ):
        raise ValueError(f"使用者資料格式無效：{json_path}")
    return users


def run_access_control(args: argparse.Namespace) -> None:
    if args.session_seconds <= 0 or args.unlock_seconds <= 0:
        raise SystemExit("--session-seconds 和 --unlock-seconds 必須大於 0。")
    if args.pir_warmup < 0:
        raise SystemExit("--pir-warmup 不能小於 0。")

    model = load_model(args.model)
    detector = load_face_detector()

    try:
        from gpiozero import Button, DigitalInputDevice, OutputDevice
    except ImportError as exc:
        raise RuntimeError("門禁功能需要安裝 gpiozero。") from exc

    stack = ExitStack()
    uart = None
    camera = None
    pir = ldr = button = None
    blue = relay = buzzer = green = red = None
    button_pressed = threading.Event()

    try:
        relay = OutputDevice(
            args.relay_pin,
            active_high=ACTIVE_HIGH_RELAY,
            initial_value=False,
        )
        stack.callback(relay.close)
        stack.callback(relay.off)

        buzzer = OutputDevice(
            args.buzzer_pin,
            active_high=ACTIVE_HIGH_BUZZER,
            initial_value=False,
        )
        stack.callback(buzzer.close)
        stack.callback(buzzer.off)

        blue = OutputDevice(args.blue_pin, initial_value=False)
        stack.callback(blue.close)
        stack.callback(blue.off)

        green = OutputDevice(args.green_pin, initial_value=False)
        stack.callback(green.close)
        stack.callback(green.off)

        red = OutputDevice(args.red_pin, initial_value=True)
        stack.callback(red.close)
        stack.callback(red.on)

        pir = DigitalInputDevice(
            args.pir_pin, pull_up=False, active_state=True
        )
        stack.callback(pir.close)
        ldr = DigitalInputDevice(
            args.ldr_pin, pull_up=True, active_state=True
        )
        stack.callback(ldr.close)

        button = Button(args.button_pin, pull_up=True, bounce_time=0.2)
        stack.callback(button.close)
        button.when_pressed = button_pressed.set

        uart, finger, fingerprint_api = connect_fingerprint(args.serial_port)
        users = load_users(args.users)
        print(
            f"HLK-ZW101 已就緒（已載入 {len(finger.templates)} 組指紋）。"
        )
        print(
            f"PIR 預熱 {args.pir_warmup:g} 秒；偵測到人後啟動攝影機及指紋驗證。"
        )

        camera = None
        session_until = 0.0
        unlock_until = 0.0
        buzzer_until = 0.0
        next_pir_sample = 0.0
        consecutive_pir_hits = 0
        error_count = 0
        face_accepted = False
        waiting_for_finger_release = False
        finger_status = "請面向攝影機或放上手指"
        warmup_until = time.monotonic() + args.pir_warmup
        exit_requested = False

        def unlock(source: str, now: float, manual: bool = False) -> None:
            nonlocal unlock_until, buzzer_until, error_count
            unlock_until = max(unlock_until, now + args.unlock_seconds)
            if manual:
                buzzer_until = max(buzzer_until, now + MANUAL_BEEP_SECONDS)
            else:
                error_count = 0
            print(f"{source}：開門 {args.unlock_seconds:g} 秒。")

        def start_camera_session(now: float) -> None:
            nonlocal camera, session_until, face_accepted
            nonlocal waiting_for_finger_release, finger_status
            if camera is None:
                camera = cv2.VideoCapture(args.camera)
                if not camera.isOpened():
                    camera.release()
                    camera = None
                    raise RuntimeError("無法開啟 webcam，請檢查 camera index。")
                face_accepted = False
                waiting_for_finger_release = False
                finger_status = "請面向攝影機或放上手指"
                print("偵測到有人：攝影機及指紋驗證已啟動。")
            session_until = max(session_until, now + args.session_seconds)

        def record_fingerprint_failure(now: float) -> None:
            nonlocal error_count, buzzer_until
            error_count += 1
            print(f"指紋比對失敗：連續錯誤 {error_count}/3。")
            if error_count >= 3:
                buzzer_until = max(
                    buzzer_until, now + BUZZER_ALARM_SECONDS
                )
                error_count = 0
                print("連續錯誤三次，蜂鳴器警報。")

        while not exit_requested:
            now = time.monotonic()

            if button_pressed.is_set():
                button_pressed.clear()
                unlock("手動按鈕", now, manual=True)

            if now >= next_pir_sample:
                next_pir_sample = now + PIR_SAMPLE_GAP
                if now < warmup_until:
                    consecutive_pir_hits = 0
                elif pir.value:
                    consecutive_pir_hits += 1
                    if consecutive_pir_hits >= PIR_CONFIRM:
                        if camera is None:
                            start_camera_session(now)
                        else:
                            session_until = max(
                                session_until, now + args.session_seconds
                            )
                else:
                    consecutive_pir_hits = 0

            now = time.monotonic()
            if camera is not None and now >= session_until:
                camera.release()
                camera = None
                cv2.destroyAllWindows()
                blue.off()
                face_accepted = False
                waiting_for_finger_release = False
                print("驗證時段結束，攝影機及補光已關閉。")

            if camera is not None:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("無法讀取 webcam 畫面。")

                dark_is_high = DARK_IS_HIGH
                if args.dark_is_low:
                    dark_is_high = not dark_is_high
                dark = bool(ldr.value) if dark_is_high else not bool(ldr.value)
                if dark:
                    blue.on()
                else:
                    blue.off()

                faces = detect_faces(detector, frame)
                face_status = "No face detected"
                face_color = (255, 255, 255)
                if len(faces) == 1:
                    x, y, width, height = faces[0]
                    face = frame[y:y + height, x:x + width]
                    name, distance, accepted = recognize_face(face, model)
                    if accepted:
                        face_status = f"FACE OK: {name} ({distance:.3f})"
                        face_color = (0, 255, 0)
                        if not face_accepted:
                            face_accepted = True
                            unlock(f"人臉驗證成功（{name}）", now)
                    else:
                        face_status = f"FACE DENIED ({distance:.3f})"
                        face_color = (0, 0, 255)
                    cv2.rectangle(
                        frame,
                        (x, y),
                        (x + width, y + height),
                        face_color,
                        2,
                    )
                elif len(faces) > 1:
                    face_status = "FACE DENIED: multiple faces"
                    face_color = (0, 165, 255)

                image_result = finger.get_image()
                if waiting_for_finger_release:
                    if image_result == fingerprint_api.NOFINGER:
                        waiting_for_finger_release = False
                elif image_result == fingerprint_api.OK:
                    waiting_for_finger_release = True
                    if finger.image_2_tz(1) != fingerprint_api.OK:
                        finger_status = "指紋影像處理失敗"
                    elif finger.finger_search() == fingerprint_api.OK:
                        matched_id = str(finger.finger_id)
                        person_name = users.get(
                            matched_id, f"未命名用戶 (ID #{matched_id})"
                        )
                        finger_status = f"指紋驗證成功：{person_name}"
                        unlock(f"指紋驗證成功（{person_name}）", now)
                    else:
                        finger_status = "指紋比對失敗"
                        record_fingerprint_failure(now)

                cv2.putText(
                    frame,
                    face_status,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    face_color,
                    2,
                )
                cv2.putText(
                    frame,
                    finger_status,
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    frame,
                    "Dark: blue fill light on" if dark else "Light: fill light off",
                    (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )
                cv2.imshow("PCA face access", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    exit_requested = True

            now = time.monotonic()
            door_open = now < unlock_until
            if door_open:
                relay.on()
                green.on()
                red.off()
            else:
                relay.off()
                green.off()
                red.on()

            if now < buzzer_until:
                buzzer.on()
            else:
                buzzer.off()

            time.sleep(POLL_INTERVAL)

    finally:
        try:
            if camera is not None:
                camera.release()
            cv2.destroyAllWindows()
        finally:
            try:
                stack.close()
            finally:
                if uart is not None:
                    uart.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PIR 觸發的人臉/指紋門禁，並提供 PCA 資料準備工具。"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    capture_parser = subparsers.add_parser("capture", help="拍攝並登記人臉")
    capture_parser.add_argument("--name", help="登記人名；不填會在程式中詢問")
    capture_parser.add_argument("--camera", type=int, default=0)
    capture_parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    capture_parser.set_defaults(run=capture_faces)

    train_parser = subparsers.add_parser("train", help="訓練 PCA 人臉模型")
    train_parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    train_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    train_parser.add_argument("--components", type=int, default=40)
    train_parser.add_argument(
        "--threshold",
        type=float,
        help="手動設定接受距離；不填會自動估算",
    )
    train_parser.set_defaults(run=train_pca)

    verify_parser = subparsers.add_parser("verify", help="使用 webcam 驗證身份")
    verify_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    verify_parser.add_argument("--camera", type=int, default=0)
    verify_parser.add_argument("--led-pin", type=int, default=27)
    verify_parser.add_argument(
        "--no-led",
        action="store_true",
        help="不使用 GPIO，方便在一般電腦測試",
    )
    verify_parser.set_defaults(run=verify_login)

    access_parser = subparsers.add_parser(
        "access",
        help="PIR 觸發人臉/指紋門禁，並控制門鎖、燈及蜂鳴器",
    )
    access_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    access_parser.add_argument("--users", type=Path, default=DEFAULT_USERS)
    access_parser.add_argument("--serial-port", default=SERIAL_PORT)
    access_parser.add_argument("--camera", type=int, default=0)
    access_parser.add_argument("--pir-pin", type=int, default=PIR_PIN)
    access_parser.add_argument("--ldr-pin", type=int, default=LDR_PIN)
    access_parser.add_argument("--blue-pin", type=int, default=BLUE_PIN)
    access_parser.add_argument("--relay-pin", type=int, default=RELAY_PIN)
    access_parser.add_argument("--buzzer-pin", type=int, default=BUZZER_PIN)
    access_parser.add_argument("--green-pin", type=int, default=GREEN_PIN)
    access_parser.add_argument("--red-pin", type=int, default=RED_PIN)
    access_parser.add_argument("--button-pin", type=int, default=BUTTON_PIN)
    access_parser.add_argument(
        "--session-seconds",
        type=float,
        default=ACCESS_SESSION_SECONDS,
        help="最後一次偵測到人後，維持攝影機/指紋驗證幾秒",
    )
    access_parser.add_argument(
        "--unlock-seconds", type=float, default=UNLOCK_SECONDS
    )
    access_parser.add_argument(
        "--pir-warmup", type=float, default=PIR_WARMUP_SECONDS
    )
    access_parser.add_argument(
        "--dark-is-low",
        action="store_true",
        help="光敏電阻輸出低電平時代表環境暗",
    )
    access_parser.set_defaults(run=run_access_control)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
