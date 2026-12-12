from collections import Counter, deque


# Recognition can fail on individual frames due to motion blur or head angle.
# Instead of trusting a single frame, we keep the last 5 results and take the
# majority vote. A name is only accepted if it appears at least 3 times.
# Currently we only track the largest face in the frame (single-person setup).
class Voter:
    def __init__(self, window=5, min_votes=3):
        self.window = window
        self.min_votes = min_votes
        self.history = deque(maxlen=window)

    def update(self, name):
        self.history.append(name)
        winner, count = Counter(self.history).most_common(1)[0]
        return winner if count >= self.min_votes else None

    def reset(self):
        self.history.clear()
