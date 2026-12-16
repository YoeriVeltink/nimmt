from players.player import Player
import numpy as np
from heuristics import heuristicSafe, heuristicLowest, heuristicCloseness, heuristicLowEatCost, heuristicIsolated, heuristicRobustAgainstTake

class HeuristicsPlayer(Player):
    def __init__(self):
        pass
    
    def applyHeuristics(self, board, hand):
        handAsArray = np.asarray(hand)

        return hand[np.argmax(heuristicCloseness(board, handAsArray)+
                              heuristicLowEatCost(board, handAsArray)+
                        # heuristicLowest(handAsArray)+
                        heuristicSafe(board, handAsArray))]

     
    def run(self, board: list[list[int]], hand: list[int],
            prevMoves: list[int], scores: list[int]) -> int: 
        return self.applyHeuristics(board, hand)