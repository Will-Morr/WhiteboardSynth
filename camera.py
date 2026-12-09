"""Live capture adapted from ScanMaxxxing/devices/basler_aca2040_35gc.

Uses the pypylon open/grab/converter path from characterize.py and the
full-frame ROI, gain ceiling, pixel format and cadence from src/lib.rs.
"""

from contextlib import contextmanager


@contextmanager
def basler(address="192.168.31.8", exposure=5000, packet_size=1500):
    from pypylon import pylon

    factory = pylon.TlFactory.GetInstance()
    info = next(
        (
            device
            for device in factory.EnumerateDevices()
            if device.GetDeviceClass() == "BaslerGigE"
            and device.GetIpAddress() == address
        ),
        None,
    )
    if info is None:
        raise RuntimeError(
            f"No Basler GigE camera at {address}. Check camera power and Ethernet."
        )
    cam = pylon.InstantCamera(factory.CreateDevice(info))
    try:
        cam.Open()
        cam.UserSetSelector.Value = "Default"
        cam.UserSetLoad.Execute()
        cam.ChunkModeActive.Value = False
        cam.OffsetX.Value = cam.OffsetY.Value = 0
        cam.Width.Value, cam.Height.Value = 2048, 1536
        cam.OffsetX.Value, cam.OffsetY.Value = 8, 4
        cam.PixelFormat.Value = "BayerRG8"
        cam.ExposureAuto.Value = "Off"
        cam.ExposureTimeAbs.Value = exposure
        cam.AutoGainRawUpperLimit.Value = 240
        cam.GainAuto.Value = "Continuous"
        cam.GevSCPSPacketSize.Value = packet_size
        cam.AcquisitionFrameRateEnable.Value = True
        cam.AcquisitionFrameRateAbs.Value = 15
        cam.MaxNumBuffer.Value = 16
        conv = pylon.ImageFormatConverter()
        conv.OutputPixelFormat = pylon.PixelType_BGR8packed
        cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)

        def read():
            result = cam.RetrieveResult(2500, pylon.TimeoutHandling_ThrowException)
            try:
                if not result.GrabSucceeded():
                    raise RuntimeError(
                        f"Basler grab failed: {result.GetErrorDescription()}"
                    )
                return conv.Convert(result).GetArray().copy()
            finally:
                result.Release()

        yield read
    finally:
        if cam.IsGrabbing():
            cam.StopGrabbing()
        if cam.IsOpen():
            cam.Close()


@contextmanager
def live_basler(address, exposure, packet_size):
    """Reopen a lost GigE stream, keeping the sequencer and preview responsive."""
    import time
    from contextlib import ExitStack
    from pypylon import genicam

    with ExitStack() as connection:
        grab = None
        retry_at = 0.0
        last_error = None

        def poll():
            nonlocal grab, retry_at, last_error
            if grab is None and time.monotonic() < retry_at:
                time.sleep(0.04)
                return None
            try:
                if grab is None:
                    grab = connection.enter_context(
                        basler(address, exposure, packet_size)
                    )
                frame = grab()
            except (genicam.GenericException, RuntimeError) as error:
                try:
                    connection.close()
                except genicam.GenericException:
                    pass  # Device removal can also fail the normal StopGrabbing call.
                grab = None
                message = str(error)
                if message != last_error:
                    print(f"Waiting for Basler: {message}", flush=True)
                    last_error = message
                retry_at = time.monotonic() + 1
                return None
            if last_error is not None:
                print("Basler reconnected", flush=True)
                last_error = None
            return frame

        yield poll
