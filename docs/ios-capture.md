# Tripod capture for StrikeVision

Keep the offline Python engine and add a small SwiftUI recorder for one test iPhone. Use [Apple’s AVCam sample](https://developer.apple.com/documentation/avfoundation/avcam-building-a-camera-app) for the session, camera permission and preview. Install full Xcode, configure development signing and pair the device. The first milestone is a local, silent, landscape recording exported through Files.

## Initial engineering estimate

| Work for one iOS engineer | Days |
|---|---:|
| Set up the app, preview and check supported formats and matrix delivery on the phone | 1–2 |
| Record video and metadata from the same frames, handle stop and export | 2–3 |
| Import the sidecar in Python, handle transforms and verify timestamps | 1–2 |
| Test sustained capture, interruptions, calibration target and measured shots | 2–3 |

Allow 6–10 engineering days for a field prototype. This estimate assumes one phone, manual export and access to a test field. Distribution, on-device analytics, cloud processing and broad device support are separate projects.

## Recording contract

- Choose a physical rear wide camera at 1×, one supported format and fixed frame duration. Start at 4K30 and test 4K60 separately. Set [stabilization](https://developer.apple.com/documentation/avfoundation/avcaptureconnection/preferredvideostabilizationmode) to off and verify the active state. Let focus settle on the playing area and lock it where supported. Record exposure and actual frame timing.
- Check [intrinsic matrix delivery](https://developer.apple.com/documentation/avfoundation/avcaptureconnection/iscameraintrinsicmatrixdeliveryenabled) before starting capture. Use AVCaptureVideoDataOutput and AVAssetWriter so each encoded sample can be associated with its matrix. Record missing attachments explicitly. Avoid any resize or crop between the sampled and written images.
- Export MOV and JSON together with a shared identifier, camera model, format, reference dimensions, orientation, zoom and stabilization. Key frame records by presentation timestamp with a common time origin and timescale. Preserve the full matrix, exposure, focus and dropped-frame events. Verify decoded timestamps against the records.
- In Python, verify session identity, dimensions and orientation. Transform intrinsics into upright pixels, including principal point shifts. Reject or split changing geometry. Retain the current equivalent-focal fallback for ordinary imports. Flag unavailable or unvalidated matrices.
- Verify focal length and principal point against a calibration board at multiple orientations with the same locked focus and capture mode. Compare fixed and refined fits on independently tape-measured placements. Test long takes for heat, storage and dropped frames. A requested camera setting alone does not establish the actual recorded geometry.
