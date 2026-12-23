"""Spawn-safe camera/Tasks worker. GUI and robot state never enter this process."""
import queue
import time


def put_latest(slot, packet):
    try:
        slot.get_nowait()
    except queue.Empty:
        pass
    try:
        slot.put_nowait(packet)
    except queue.Full:
        pass  # A feeder race can drop a frame; never wait or build a backlog.


def camera_worker(model_path, camera_index, slot, stop):
    cap = None
    try:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from .webcam_demo import xyz
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO, num_hands=2)
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f'Cannot open camera {camera_index}')
        stamp = -1
        with vision.HandLandmarker.create_from_options(options) as detector:
            while not stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError('Camera read failed')
                frame = cv2.flip(frame, 1)
                stamp = max(stamp+1, time.monotonic_ns()//1_000_000)
                result = detector.detect_for_video(mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), stamp)
                n = len(result.hand_landmarks)
                packet = dict(timestamp=stamp/1000, frame=frame, count=n,
                              world=None, image=None, hand=None, error=None)
                if n == 1 and len(result.hand_world_landmarks) == 1 and result.handedness and result.handedness[0]:
                    packet.update(world=xyz(result.hand_world_landmarks[0]),
                                  image=xyz(result.hand_landmarks[0]),
                                  hand=result.handedness[0][0].category_name)
                put_latest(slot, packet)
    except Exception as error:
        put_latest(slot, dict(error=f'{type(error).__name__}: {error}'))
    finally:
        if cap is not None:
            cap.release()
        # Do not hang process exit waiting for an unread frame feeder.
        slot.cancel_join_thread()
