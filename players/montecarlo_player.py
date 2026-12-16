from players.player import Player
from players.heuristics_player import HeuristicsPlayer
from players.random_player import RandomPlayer
from players.partially_fixed_player import PartiallyFixedPlayer
from config import ROWS, N_PLAYERS, N_OPP, BULLS, N_CARDS, N_INITIAL_CARDS
import numpy as np
from players.random_player import RandomPlayer
from collections import deque
from game_state import GameState
from copy import copy, deepcopy

class MontecarloPlayer(Player):
 
    def __init__(self, budget=3000):
        self.unrevealedCards = np.arange(1,104+1, dtype=np.int8)
        self.roundsPlayed = 0

        self.rng = np.random.default_rng(seed=123)
        self.M = budget

        # self.my_hand = list(map(int,input("Input hand:").split()))
        # self.shrinkUnrevealedCards(self.my_hand)

        # initial_board_cards = list(map(int,input("Init board:").split()))
        # self.shrinkUnrevealedCards(initial_board_cards)

    def initializeRandomHands(self):
        return self.rng.choice(self.unrevealedCards, 
                                size=(N_OPP,N_INITIAL_CARDS-self.roundsPlayed), 
                                replace=False).tolist()

    def shrinkUnrevealedCards(self, cards):
        self.unrevealedCards = self.unrevealedCards[~np.isin(self.unrevealedCards,cards)]
    
    def montecarlo(self, board, hand, scores):
        if self.roundsPlayed== N_INITIAL_CARDS:
            return

        iterationsPerCard = int(round(self.M/len(hand)))

        simulatedScores = np.zeros(shape=(iterationsPerCard, len(hand), len(scores)))

        for i in range(iterationsPerCard):
            
            hands = [copy(hand)]
            oppHands = self.initializeRandomHands()
            hands += oppHands

            for cardIdx in range(len(hand)):
            
                cardToPlay = hand[cardIdx]

                simGs = GameState(deepcopy(hands), copy(board[:,2]), copy(board[:,1]), copy(scores), 
                                  [PartiallyFixedPlayer(deque([cardToPlay])), 
                                   RandomPlayer(), RandomPlayer(), RandomPlayer()])
                
                simulatedScores[i][cardIdx] = simGs.scores

        # print(simulatedScores.mean(axis=0))
        
        #For now disregard the mean scores of the opponents when deciding card to play
        playIdx = np.argmin(simulatedScores[:, :, 0].mean(axis=0))
        return hand[playIdx]
        

    def run(self, board: list[list[int]], hand: list[int], 
            prevMoves: list[int], scores: list[int]) -> int:

        #First round
        if np.all(board[:, 1] == 1) and np.all(np.array(scores) == 0):
            self.shrinkUnrevealedCards(hand)
            self.shrinkUnrevealedCards(board[:, 2])

        self.shrinkUnrevealedCards(prevMoves)
        card = self.montecarlo(board, hand, scores)
        self.roundsPlayed += 1

        return card