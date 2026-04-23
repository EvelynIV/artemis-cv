"""Demo WebRTC 推理录盘客户端：发送本地视频，接收检测结果并写出叠加视频。"""

import argparse
import asyncio
import contextlib
import queue
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import grpc
import av
from aiortc import RTCPeerConnection, RTCSessionDescription
from av import VideoFrame
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from artemis_cv.protos.detector import common_pb2
from artemis_cv.protos.detector import webrtc_detector_pb2 as pb2
from artemis_cv.protos.detector import webrtc_detector_pb2_grpc as pb2_grpc
from tests.demo_webrtc.demo_infer_client import (
    FRAME_DOWNSAMPLE,
    LATEST_DETECTION_HOLD_SECONDS,
    MAX_PENDING_DETECTIONS,
    MAX_PENDING_FRAMES,
    SCORE_THRESHOLD,
    SERVER_ADDR,
    SYNC_WAIT_SECONDS,
    VIDEO_PATH,
    VideoDisplayPlayer,
    VideoFileTrack,
)

DEFAULT_OUTPUT_PATH = ROOT / "data-bin" / "output" / "webrtc_infer_record.mp4"
SEND_SPEED = 4.0
VIDEO_CODEC = "libx264"


class FastVideoFileTrack(VideoFileTrack):
    """按倍速发送本地视频帧，保留原始 frame pts 便于服务端按视频时间同步。"""

    def __init__(
        self,
        video_path: Path,
        loop: bool = True,
        frame_downsample: int = 1,
        speed: float = 1.0,
    ):
        super().__init__(
            video_path=video_path,
            loop=loop,
            frame_downsample=frame_downsample,
        )
        self.speed = max(0.01, speed)

    async def recv(self) -> VideoFrame:
        source_frame_index = self._send_index * self.frame_downsample
        target = self._start + source_frame_index / (self.source.fps * self.speed)
        wait = target - time.time()
        if wait > 0:
            await asyncio.sleep(wait)

        bgr = None
        frame_index = 0
        for _ in range(self.frame_downsample):
            bgr, frame_index, _ = self.source.read_next()

        self._send_index += 1
        frame = VideoFrame.from_ndarray(bgr, format="bgr24")
        frame.pts = frame_index
        frame.time_base = self.source.time_base
        return frame


class FastVideoDisplayPlayer(VideoDisplayPlayer):
    """按倍速读取本地显示帧，让录制端和 WebRTC 发送端保持同一墙钟速度。"""

    def __init__(self, video_path: Path, loop: bool = True, speed: float = 1.0):
        super().__init__(video_path=video_path, loop=loop)
        self.speed = max(0.01, speed)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                img, frame_index, pts_ms = self.source.read_next()
            except EOFError:
                break

            target = self._start + frame_index / (self.source.fps * self.speed)
            wait = target - time.time()
            if wait > 0:
                time.sleep(wait)

            try:
                self.display_queue.put_nowait(
                    (img, frame_index, pts_ms, time.monotonic())
                )
            except queue.Full:
                try:
                    self.display_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.display_queue.put_nowait(
                        (img, frame_index, pts_ms, time.monotonic())
                    )
                except queue.Full:
                    pass


def draw_detection_overlay(
    img,
    sync_id: int,
    display_frame_index: int,
    waited: float,
    display_reply: pb2.StreamDetectionsReply | None,
    using_fallback: bool,
) -> None:
    detection_frame_id = display_reply.frame_id if display_reply is not None else None
    sync_status = "fallback" if using_fallback else "synced"
    if display_reply is None:
        sync_status = "missing"

    if display_reply and display_reply.detections:
        for det in display_reply.detections:
            geom = det.geometry
            if geom.HasField("point"):
                px = int(geom.point.x)
                py = int(geom.point.y)
                cv2.circle(img, (px, py), 10, (0, 0, 255), -1)
                cv2.circle(img, (px, py), 12, (255, 255, 255), 2)
                cv2.putText(
                    img,
                    f"{det.class_name} {det.score:.3f}",
                    (px + 15, py - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    1,
                )
    else:
        cv2.putText(
            img,
            f"no synced detections sync_id={sync_id} wait={waited*1000:.0f}ms",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 200, 255),
            2,
        )

    cv2.putText(
        img,
        f"display frame_index={display_frame_index} sync_id={sync_id}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        img,
        f"detection sync_id={detection_frame_id} status={sync_status}",
        (10, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255) if using_fallback else (0, 255, 0),
        2,
    )


class H264VideoWriter:
    def __init__(
        self,
        output_path: Path,
        fps: float,
        width: int,
        height: int,
        codec: str = VIDEO_CODEC,
    ) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(output_path), mode="w")
        self.stream = self.container.add_stream(codec, rate=max(1, round(fps)))
        self.stream.width = width
        self.stream.height = height
        self.stream.pix_fmt = "yuv420p"
        self._closed = False

    def write(self, bgr) -> None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frame = VideoFrame.from_ndarray(rgb, format="rgb24")
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def release(self) -> None:
        if self._closed:
            return
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()
        self._closed = True


def create_video_writer(
    output_path: Path,
    fps: float,
    width: int,
    height: int,
    codec: str,
) -> H264VideoWriter:
    try:
        return H264VideoWriter(
            output_path=output_path,
            fps=fps,
            width=width,
            height=height,
            codec=codec,
        )
    except av.AVError as exc:
        raise RuntimeError(
            f"Failed to create {codec} video writer for {output_path}"
        ) from exc


def get_video_frame_count(video_path: Path) -> int | None:
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            return None
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        return frame_count if frame_count > 0 else None
    finally:
        capture.release()


async def run_record_client(
    server_addr: str,
    video_path: Path,
    output_path: Path,
    score_threshold: float,
    frame_downsample: int,
    speed: float,
    codec: str,
    max_frames: int | None,
) -> None:
    channel = grpc.aio.insecure_channel(server_addr)
    stub = pb2_grpc.WebRtcDetectorEngineStub(channel)

    tqdm.write(f"Connecting to {server_addr} ...")
    reply = await stub.CreateStream(
        pb2.CreateStreamRequest(
            config=common_pb2.StreamConfig(
                video_codec="vp8",
                score_threshold=score_threshold,
            )
        )
    )
    stream_id = reply.stream_id
    tqdm.write(f"Stream created: {stream_id}")

    pc = RTCPeerConnection()
    display_player = FastVideoDisplayPlayer(
        video_path=video_path,
        loop=False,
        speed=speed,
    )
    video_track = FastVideoFileTrack(
        video_path=video_path,
        loop=False,
        frame_downsample=frame_downsample,
        speed=speed,
    )
    pc.addTrack(video_track)

    await pc.setRemoteDescription(
        RTCSessionDescription(sdp=reply.offer.sdp, type=reply.offer.type)
    )
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)
    while pc.iceGatheringState != "complete":
        await asyncio.sleep(0.1)

    await stub.UpdateStream(
        pb2.StreamSignal(
            stream_id=stream_id,
            answer=pb2.SessionDescription(
                type=pc.localDescription.type,
                sdp=pc.localDescription.sdp,
            ),
        )
    )
    tqdm.write(
        f"WebRTC connected; recording annotated output at {speed:.2f}x send speed ..."
    )
    display_player.start()

    detection_by_sync_id: OrderedDict[int, pb2.StreamDetectionsReply] = OrderedDict()
    det_lock = threading.Lock()
    latest_detection: pb2.StreamDetectionsReply | None = None
    latest_detection_at = 0.0

    def pop_detection(sync_id: int) -> pb2.StreamDetectionsReply | None:
        return detection_by_sync_id.pop(sync_id, None)

    async def recv_detections():
        nonlocal latest_detection, latest_detection_at
        try:
            async for det_reply in stub.StreamDetections(
                pb2.StreamDetectionsRequest(stream_id=stream_id)
            ):
                with det_lock:
                    detection_by_sync_id[det_reply.frame_id] = det_reply
                    if det_reply.detections:
                        latest_detection = det_reply
                        latest_detection_at = time.monotonic()
                    while len(detection_by_sync_id) > MAX_PENDING_DETECTIONS:
                        detection_by_sync_id.popitem(last=False)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            tqdm.write(f"Detection stream ended: {exc}")

    det_task = asyncio.ensure_future(recv_detections())
    stop_event = threading.Event()
    error: list[BaseException] = []
    written = 0
    total_frames = get_video_frame_count(video_path)
    if max_frames is not None:
        total_frames = min(max_frames, total_frames) if total_frames else max_frames

    def record_loop():
        nonlocal written
        pending_frames: OrderedDict[int, tuple] = OrderedDict()
        writer = None

        try:
            with tqdm(
                total=total_frames,
                desc="Recording",
                unit="frame",
                dynamic_ncols=True,
            ) as progress:
                while not stop_event.is_set():
                    try:
                        img, frame_index, pts_ms, queued_at = (
                            display_player.display_queue.get(timeout=0.05)
                        )
                        pending_frames[pts_ms] = (img, frame_index, queued_at)
                        while len(pending_frames) > MAX_PENDING_FRAMES:
                            pending_frames.popitem(last=False)
                    except queue.Empty:
                        pass

                    while True:
                        try:
                            img, frame_index, pts_ms, queued_at = (
                                display_player.display_queue.get_nowait()
                            )
                            pending_frames[pts_ms] = (img, frame_index, queued_at)
                            while len(pending_frames) > MAX_PENDING_FRAMES:
                                pending_frames.popitem(last=False)
                        except queue.Empty:
                            break

                    source_done = (
                        display_player._thread is not None
                        and not display_player._thread.is_alive()
                    )
                    if not pending_frames:
                        if source_done:
                            break
                        continue

                    sync_id, (img, display_frame_index, queued_at) = next(
                        iter(pending_frames.items())
                    )

                    with det_lock:
                        det_reply = pop_detection(sync_id)
                        fallback_reply = latest_detection
                        fallback_age = time.monotonic() - latest_detection_at

                    waited = time.monotonic() - queued_at
                    if det_reply is None and waited < SYNC_WAIT_SECONDS and not source_done:
                        continue

                    pending_frames.pop(sync_id, None)

                    display_reply = det_reply
                    using_fallback = False
                    if (
                        display_reply is None
                        and fallback_reply is not None
                        and fallback_reply.detections
                        and fallback_age <= LATEST_DETECTION_HOLD_SECONDS
                    ):
                        display_reply = fallback_reply
                        using_fallback = True

                    draw_detection_overlay(
                        img=img,
                        sync_id=sync_id,
                        display_frame_index=display_frame_index,
                        waited=waited,
                        display_reply=display_reply,
                        using_fallback=using_fallback,
                    )

                    if writer is None:
                        height, width = img.shape[:2]
                        fps = display_player.source.fps / max(1, frame_downsample)
                        writer = create_video_writer(
                            output_path=output_path,
                            fps=fps,
                            width=width,
                            height=height,
                            codec=codec,
                        )

                    writer.write(img)
                    written += 1
                    progress.update(1)
                    if max_frames is not None and written >= max_frames:
                        break
        except BaseException as exc:
            error.append(exc)
            stop_event.set()
        finally:
            if writer is not None:
                writer.release()

    record_thread = threading.Thread(target=record_loop, daemon=True)
    record_thread.start()

    try:
        while record_thread.is_alive():
            await asyncio.sleep(0.1)
            if error:
                raise error[0]
    except KeyboardInterrupt:
        tqdm.write("Interrupted; closing recorder ...")
    finally:
        stop_event.set()
        det_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await det_task
        display_player.close()
        video_track.close()
        await pc.close()
        await channel.close()
        record_thread.join(timeout=2)

    if error:
        raise error[0]
    tqdm.write(f"saved video: {output_path}")
    tqdm.write(f"frames: {written}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo WebRTC 推理录盘客户端")
    parser.add_argument("--server", default=SERVER_ADDR, help="gRPC 服务端地址")
    parser.add_argument("--video", type=Path, default=VIDEO_PATH, help="输入视频路径")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="叠加检测结果后的输出视频路径",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=SCORE_THRESHOLD,
        help="检测分数阈值",
    )
    parser.add_argument(
        "--frame-downsample",
        type=int,
        default=FRAME_DOWNSAMPLE,
        help="WebRTC 推理侧抽帧间隔",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=SEND_SPEED,
        help="发送和录盘读取倍速；输出视频 fps 保持原视频速度",
    )
    parser.add_argument(
        "--codec",
        default=VIDEO_CODEC,
        help="输出视频编码器；默认 libx264(H.264)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="最多录制帧数；默认录完整个输入视频",
    )
    args = parser.parse_args()

    asyncio.run(
        run_record_client(
            server_addr=args.server,
            video_path=args.video,
            output_path=args.output,
            score_threshold=args.score_threshold,
            frame_downsample=max(1, args.frame_downsample),
            speed=max(0.01, args.speed),
            codec=args.codec,
            max_frames=args.max_frames,
        )
    )


if __name__ == "__main__":
    main()
