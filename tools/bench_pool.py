import time
from data.stream import StreamPool

if __name__ == "__main__":
    for n in (8, 16):
        pool = StreamPool(n_workers=n, T=200)
        for _ in range(n):
            pool.get()  # warm-up: one episode per worker
        t = time.time(); k = 0
        while time.time() - t < 25:
            pool.get(); k += 1
        print(f"{n} workers: {k * 200 / (time.time() - t):.0f} frames/s", flush=True)
        pool.close()
