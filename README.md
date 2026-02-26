#Real Time Air Drawing using OpenCV

A real-time finger drawing application that uses your laptop webcam to track your hand and lets you draw on screen using just your index finger — no touchscreen or stylus needed.

Built with **Python**, **OpenCV**, and **MediaPipe**.

---

## Workflow

1. Webcam captures live video feed
2. MediaPipe detects your hand and returns 21 landmark points
3. Index fingertip position (landmark #8) is extracted as x, y coordinates
4. Coordinates are drawn as lines on a virtual canvas overlaid on the video
5. Canvas and webcam feed are merged and displayed in real time

---

## Controls

| Gesture | Action |
|---|---|
| ☝️ Index finger up | Draw |
| ✌️ Index + Middle fingers up | Lift pen |
| Hover finger over color | Select color |
| Press `c` | Clear canvas |
| Press `q` | Quit |

---

## Tech Stack

- Python 3.12
- OpenCV
- MediaPipe
- NumPy
