from players.player import Player

class HighestPlayer(Player):
    def __init__(self):
        pass

    def run(self, board: list[list[int]], hand: list[int],
            prev_moves: list[int], scores: list[int]) -> int: 
        return sorted(hand)[-1]
