import numpy as np
import matplotlib.pyplot as plt
import copy
import time
from Helper import findLargestSmaller, findSmallestBullSum
from Heuristics import heuristicCloseness, heuristicLowEatCost, heuristicLowest, heuristicSafe
from numba import njit

N_OPP = 3
INITIAL_N_CARDS = 10
rng = np.random.default_rng(seed=42)

lookupTable = [0] * 105   # indices 0..104, ignore index 0
for c in range(1, 105):
    if c == 55:
        lookupTable[c] = 7
    elif c % 11 == 0:
        lookupTable[c] = 5
    elif c % 10 == 0:
        lookupTable[c] = 3
    elif c % 5 == 0:
        lookupTable[c] = 2
    else:
        lookupTable[c] = 1
lookupTable = np.array(lookupTable)


def _readOnly(arr: np.ndarray):
    ro = arr.view()
    ro.flags.writeable = False

    return ro


class GameState:
    def __str__(self):
        return f"Board: {self.board} \n My hand: {self.my_hand} \n Unrevealed cards: {self.unrevealed_Cards} \n Accumulated bulls: {self.scores}"
 
    def __init__(self):
        self.unrevealed_Cards = np.arange(1,104+1, dtype=np.int8)
        self.rounds_played = 0
        self.scores = np.zeros(N_OPP+1)

        self.my_hand = list(map(int,input("Input hand:").split()))
        self.shrinkUnrevealedCards(self.my_hand)

        initial_board_cards = list(map(int,input("Init board:").split()))
        self.shrinkUnrevealedCards(initial_board_cards)

        self.board = np.zeros(shape=(4,3), dtype=np.int8) #four rows x bulls,cards,face 
        self.board[:,2] = initial_board_cards
        self.board[:,1] = 1
        self.board[:,0] = lookupTable[initial_board_cards]

    #Don't need to shrink here
    def initializeRandomHands(self):
        self.hands = rng.choice(self.unrevealed_Cards, size=(N_OPP,INITIAL_N_CARDS-self.rounds_played), replace=False).tolist()
        # self.shrinkUnrevealedCards(self.hands)

    def shrinkUnrevealedCards(self, cards):
        self.unrevealed_Cards = self.unrevealed_Cards[~np.isin(self.unrevealed_Cards,cards)]

    def lay(self, card, simulation: bool):
        readOnlyBoard = _readOnly(self.board)

        row_idx = findLargestSmaller(readOnlyBoard, card)

        penalty = 0
        
        if row_idx==-1:
            if simulation:
                row_idx = findSmallestBullSum(readOnlyBoard)
            else:
                row_idx = int(input(f"input which row was taken by {card}:"))
            row = self.board[row_idx]
            penalty = row[0]
            row[0] = lookupTable[card]
            row[1] = 1
            row[2] = card
        else:
            row = self.board[row_idx]
            if row[1] == 5:
                penalty = row[0]
                row[0] = lookupTable[card]
                row[1] = 1
            else:
                row[0] += lookupTable[card]
                row[1] += 1
            row[2] = card

        return penalty
    
    def reveal(self, cards, simulation:bool):
        scores = np.zeros(N_OPP+1)
        player_card = cards[0]
        sorted_cards = sorted(cards)
        for i in range(len(sorted_cards)):           
            penalty = self.lay(sorted_cards[i], simulation=simulation)
            if sorted_cards[i] == player_card:
                scores[0] = penalty
            else:
                for player_id in range(1,N_OPP+1):
                    if cards[player_id] == sorted_cards[i]:
                        scores[player_id] = penalty    

        if not simulation:
            self.shrinkUnrevealedCards(cards)

        #removes the card that you played from your hand
        self.my_hand.remove(player_card)

        if simulation:
            for i in range(0, len(self.hands)):
                self.hands[i].remove(cards[i+1]) #card 0 is player, so card 1 corresponds to opp 0


        self.scores += scores
        self.rounds_played += 1
    
    def applyHeuristics(self, hand):
        readOnlyBoard = _readOnly(self.board)
        handAsArray = np.asarray(hand)

        #Since all heuristics are bool arrays int8 is enough
        return np.argmax(heuristicCloseness(readOnlyBoard, handAsArray).astype(np.int8)+
                         heuristicLowEatCost(readOnlyBoard, handAsArray).astype(np.int8)+
                         heuristicLowest(handAsArray).astype(np.int8)+
                         heuristicSafe(readOnlyBoard, handAsArray).astype(np.int8))
    
    def montecarlo(self):
        if self.rounds_played==10:
            return

        rounds_left = 10 - self.rounds_played

        M = 5000//rounds_left
        
        simulated_scores = np.zeros(shape=(len(self.my_hand)))
        for m in range(M):
            gs_copy = copy.deepcopy(self)
            gs_copy.initializeRandomHands()

            card_index = 0
            for card in self.my_hand:
               

                gs_copy2 = copy.deepcopy(gs_copy)
                simulated_scores[card_index]+=(np.argmin(gs_copy2.singleSimulation(card))==0)
                card_index +=1


            if (m % 100 == 0):
                print(f"run:{m}/{M}", "Running totals:", simulated_scores)
        print(f"run:{M}/{M}", "Running totals:", simulated_scores)
            # plt.figure()
            # plt.title(f"Card: {card}, mean: {simulated_scores[:,0].mean()}, std: {simulated_scores[:,0].std()}")
            # plt.hist(simulated_scores[:,0])
            # plt.show(block=False)

    #Assumes at most 9 rounds played
    def singleSimulation(self, card):
        
        # print("Doing a single simulation")
        # print("The initialized hands are:")
        # print(gs_copy.hands)      

        cards = [card]
        for i in range(N_OPP):
            cards.append(self.hands[i][self.applyHeuristics(self.hands[i])])
        # print("The cards that are going to be played by heur:", cards)
        self.reveal(cards, simulation=True)

        while(self.rounds_played != 10):
            cards = [self.my_hand[self.applyHeuristics(self.my_hand)]]
            for i in range(N_OPP):
                cards.append(self.hands[i][self.applyHeuristics(self.hands[i])])
            # print("The cards that are going to be played by heur:", cards)
            self.reveal(cards, simulation=True)
            # print("Round: ", gs_copy.rounds_played)
            # gs_copy.__print__()
            # print("Hands: ",gs_copy.hands)      
         
        return self.scores





    
def main():
    gs = GameState()
    print(gs)
    while(gs.rounds_played != 10):
        gs.montecarlo()
        print("Here are the unrevealed cards:", gs.unrevealed_Cards)
        cards_played = list(map(int,input("Input which cards are played: (player,opp1,opp2,opp3,...)").split()))
        gs.__print__()
        gs.reveal(cards=cards_played, simulation=False)
        print(gs)
        print("Here is the actual current boardstate again:")
        print(gs)
        

if __name__ == "__main__":
    main()
