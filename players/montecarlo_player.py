from players.player import Player
from players.random_player import RandomPlayer
from players.partially_fixed_player import PartiallyFixedPlayer
from config import N_OPP, N_INITIAL_CARDS
import numpy as np
from players.random_player import RandomPlayer
from collections import deque
from game_manager import GameState
from copy import copy, deepcopy

class MontecarloPlayer(Player):
 
    def __init__(self, budget=3000):
        self.unrevealedCards = np.arange(1,104+1, dtype=np.int8)
        self.round_played = 0

        self.rng = np.random.default_rng(seed=123)
        self.M = budget

    def initialize_random_hands(self):
        return self.rng.choice(self.unrevealed_cards, 
                                size=(N_OPP,N_INITIAL_CARDS-self.round_played), 
                                replace=False).tolist()

    def shrink_unrevealed_cards(self, cards):
        self.unrevealed_cards = self.unrevealed_cards[~np.isin(self.unrevealed_cards,cards)]
    
    def montecarlo(self, board, hand, scores):
        if self.round_played== N_INITIAL_CARDS:
            return

        iterations_per_card = int(round(self.M/len(hand)))

        simulated_scores = np.zeros(shape=(iterations_per_card, len(hand), len(scores)))

        for i in range(iterations_per_card):
            
            hands = [copy(hand)]
            opp_hands = self.initialize_random_hands()
            hands += opp_hands

            for card_idx in range(len(hand)):
            
                cardToPlay = hand[card_idx]

                sim_gs = GameState(deepcopy(hands), copy(board[:,2]), copy(board[:,1]), copy(scores), 
                                  [PartiallyFixedPlayer(deque([cardToPlay])), 
                                   RandomPlayer(), RandomPlayer(), RandomPlayer()])
                
                simulated_scores[i][card_idx] = sim_gs.scores
        
        #For now disregard the mean scores of the opponents when deciding card to play
        playIdx = np.argmin(simulated_scores[:, :, 0].mean(axis=0))
        return hand[playIdx]
        

    def run(self, board: list[list[int]], hand: list[int], 
            prev_moves: list[int], scores: list[int]) -> int:

        #First round

        #TODO initial prev moves has changed. maybe merge this with montecarlo player
        #unify the unrevealed shrinking logic
        if np.all(board[:, 1] == 1) and np.all(np.array(scores) == 0):
            self.shrink_unrevealed_cards(hand)
            self.shrink_unrevealed_cards(board[:, 2])

        self.shrink_unrevealed_cards(prev_moves)
        card = self.montecarlo(board, hand, scores)
        self.round_played += 1

        return card