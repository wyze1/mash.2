"""Usage:
  python make.py all                 render all nine scenes (2 at a time) and join into haul_of_worlds.mp4
  python make.py scene N             render one scene (1-9) to build/sN.mp4
  python make.py still N T [out]     save a PNG of scene N at time T seconds (quick preview)
"""
import os
import subprocess
import sys
import time
import cv2
import scenes

OUT = "build"
COUNT = len(scenes.SCENES)


def still(n, t, out):
    sc = scenes.SCENES[n - 1]()
    img = None
    for tt in [x * 0.25 for x in range(int(t * 4) + 1)] + [t]:
        img = sc.frame(tt)
    cv2.imwrite(out, img)


def main():
    os.makedirs(OUT, exist_ok=True)
    a = sys.argv[1:] or ["all"]
    if a[0] == "scene":
        n = int(a[1])
        scenes.SCENES[n - 1]().run(n, OUT)
    elif a[0] == "still":
        still(int(a[1]), float(a[2]), a[3] if len(a) > 3 else f"{OUT}/still.png")
    else:
        pending, running = list(range(1, COUNT + 1)), []
        while pending or running:
            while pending and len(running) < 2:
                n = pending.pop(0)
                running.append(subprocess.Popen([sys.executable, "make.py", "scene", str(n)]))
            for p in running[:]:
                if p.poll() is not None: running.remove(p)
            time.sleep(2)
        with open(f"{OUT}/list.txt", "w") as f:
            for n in range(1, COUNT + 1): f.write(f"file 's{n}.mp4'\n")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{OUT}/list.txt",
                        "-c", "copy", "haul_of_worlds.mp4"], check=True)


if __name__ == "__main__":
    main()
