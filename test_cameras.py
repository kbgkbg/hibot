#!/usr/bin/env python3
"""
Simple camera test script
Tests both left and right cameras by capturing a single frame from each
"""

import cv2
import sys
import time

def test_camera(device_path, camera_name):
    """Test a single camera by capturing a frame"""
    print(f"\n🎥 Testing {camera_name} ({device_path})...")

    # Try to open the camera
    cap = cv2.VideoCapture(device_path, cv2.CAP_V4L2)

    if not cap.isOpened():
        print(f"❌ Failed to open {camera_name}")
        return False

    # Set resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Get actual resolution
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    print(f"  ✓ Camera opened: {width}x{height} @ {fps}fps")

    # Warm up - skip first few frames
    print(f"  ⏳ Warming up camera...")
    for _ in range(5):
        ret, frame = cap.read()
        time.sleep(0.1)

    # Capture a frame
    ret, frame = cap.read()

    if ret and frame is not None:
        print(f"  ✓ Frame captured: shape={frame.shape}, dtype={frame.dtype}")

        # Save the frame
        filename = f"{camera_name.lower().replace(' ', '_')}_test.jpg"
        cv2.imwrite(filename, frame)
        print(f"  💾 Saved test image: {filename}")

        cap.release()
        return True
    else:
        print(f"  ❌ Failed to capture frame from {camera_name}")
        cap.release()
        return False

def main():
    print("=" * 70)
    print("🎥 Camera Test Utility")
    print("=" * 70)

    # Test left camera
    left_success = test_camera("/dev/cam_left", "Left Camera")

    # Test right camera
    right_success = test_camera("/dev/cam_right", "Right Camera")

    # Summary
    print("\n" + "=" * 70)
    print("📊 Test Summary:")
    print(f"  Left Camera:  {'✅ PASS' if left_success else '❌ FAIL'}")
    print(f"  Right Camera: {'✅ PASS' if right_success else '❌ FAIL'}")
    print("=" * 70)

    if left_success and right_success:
        print("✅ Both cameras working properly!")
        return 0
    else:
        print("❌ One or more cameras failed")
        return 1

if __name__ == "__main__":
    sys.exit(main())
