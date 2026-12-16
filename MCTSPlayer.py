from Player import Player
from HeuristicsPlayer import HeuristicsPlayer
from RandomPlayer import RandomPlayer
from PartiallyFixedPlayer import PartiallyFixedPlayer
from Config import ROWS, N_PLAYERS, N_OPP, BULLS, N_CARDS, N_INITIAL_CARDS
import numpy as np
from RandomPlayer import RandomPlayer
from collections import deque
from GameState import GameState
from copy import copy, deepcopy
from Tree import Node

class MCTSPlayer(Player):
 
    def __init__(self, budget=3000, exploration=30):
        self.unrevealedCards = np.arange(1,104+1, dtype=np.int8)
        self.roundsPlayed = 0

        self.rng = np.random.default_rng(seed=123)
        self.M = budget
        self.exploration = exploration

    def initializeRandomHands(self):
        return self.rng.choice(self.unrevealedCards, 
                                size=(N_OPP,N_INITIAL_CARDS-self.roundsPlayed), 
                                replace=False).tolist()

    def shrinkUnrevealedCards(self, cards):
        self.unrevealedCards = self.unrevealedCards[~np.isin(self.unrevealedCards,cards)]
    
    def openLoop(self, board, hand):

       
        root = Node(cards_to_play=deque(),
                    hand = set(hand),
                    board=board,
                    exploration=self.exploration)

        for i in range(self.M):
            hands = [copy(hand)]
            oppHands = self.initializeRandomHands()
            hands += oppHands
            root.select(hands=hands)

        max_visits = 0
        max_visits_card = -1
        # print(root.n_visits, root.total_score/root.n_visits)
        for card, child in root.children.items():
            # print("I am one level deep")
            # print(card, child.n_visits, child.total_score/child.n_visits, child.ucb(root.n_visits))

            # for card_2, child_2 in child.children.items():
            #     print("I am two level deep")
            #     print(card_2, child_2.n_visits, child_2.total_score/child_2.n_visits, child_2.ucb(child.n_visits))
        
        
        
            if child.n_visits > max_visits:
                max_visits = child.n_visits
                max_visits_card = card

        return max_visits_card
        
        

    def run(self, board: list[list[int]], hand: list[int], 
            prevMoves: list[int], scores: list[int]) -> int:

        #First round
        if np.all(board[:, 1] == 1) and np.all(np.array(scores) == 0):
            self.shrinkUnrevealedCards(hand)
            self.shrinkUnrevealedCards(board[:, 2])

        self.shrinkUnrevealedCards(prevMoves)
        card = self.openLoop(board, hand)
        self.roundsPlayed += 1

        return card