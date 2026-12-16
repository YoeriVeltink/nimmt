from abc import ABC, abstractmethod

class Player(ABC):
    def __init__(self):
        pass

    #Determine card to play based on board state, current hand, and cards opponents played last
    @abstractmethod
    def run(self, board: list[list[int]], hand: list[int], 
            prev_moves: list[int], scores: list[int]) -> int: 
        pass

    #TODO: player can choose which row to take in the case no lay is possible
    # @abstractmethod
    # def take(self, board: list[list[int]], hand: list[int], currentMoves: list[int]) -> int:
    #     pass