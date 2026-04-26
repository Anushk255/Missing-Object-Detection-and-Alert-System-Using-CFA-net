# attention.py

from collections import deque, Counter

class FrameAttention:

    def __init__(self, history=5):
        self.history = history
        self.frames = deque(maxlen=history)

    def update(self, objects):
        self.frames.append(objects)

    def get_stable_objects(self):

        all_objs = []

        for f in self.frames:
            all_objs.extend(f)

        count = Counter(all_objs)

        stable = []
        threshold = self.history // 2

        for obj, freq in count.items():
            if freq >= threshold:
                stable.append(obj)

        return stable
