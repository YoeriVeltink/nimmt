from players.player import Player

class RandomPlayer(Player):
    def __init__(self):
        pass

    #assume the hand is initialized randomly
    def run(self, board: list[list[int]], hand: list[int],
            prevMoves: list[int], scores: list[int]) -> int: 
        return hand[0]
