from Player import Player
import numpy as np
from Heuristics import heuristicSafe, heuristicLowest, heuristicCloseness, heuristicLowEatCost

class HeuristicsPlayer(Player):
    def __init__(self):
        pass
    
    def applyHeuristics(self, board, hand):
        handAsArray = np.asarray(hand)

        return hand[np.argmax(heuristicCloseness(board, handAsArray).astype(np.int64)+
                              heuristicLowEatCost(board, handAsArray).astype(np.int64)+
                        heuristicLowest(handAsArray).astype(np.int64)+
                        heuristicSafe(board, handAsArray).astype(np.int64))]

     
    def run(self, board: list[list[int]], hand: list[int],
            prevMoves: list[int], scores: list[int]) -> int: 
        return self.applyHeuristics(board, hand)
