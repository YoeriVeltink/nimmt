from game_state import GameState
from players.heuristics_player import HeuristicsPlayer
from players.random_player import RandomPlayer
from players.highest_player import HighestPlayer
from players.montecarlo_player import MontecarloPlayer
from players.mcts_player import MCTSPlayer
import numpy as np
from config import N_OPP

def main():

    #draw hands
    dealing_rng = np.random.default_rng(seed=42)
    my_rng = np.random.default_rng(123)
    opp_rngs = [np.random.default_rng(i) for i in range(67, 67+N_OPP)]

    scores_across = []

    S = 10
    for i in range(S):
        cards = np.arange(104)+1
        dealing_rng.shuffle(cards)
        cards = list(cards)

        gs = GameState(hands=[cards[:10],
                                cards[10:20],
                                cards[20:30],
                                cards[30:40]],
                        initial_board_cards=cards[40:44],
                        depths=[1,1,1,1],
                        scores=[0,0,0,0],
                        players=[MCTSPlayer(budget=1000, rng=my_rng)] + [HeuristicsPlayer(rng=rng_i) for rng_i in opp_rngs]
                        )  
        
        scores_across.append(np.array(gs.scores))  
        print(f"{i+1}/{S}", gs.scores)

    print(np.mean(scores_across, axis=0), np.std(scores_across, axis=0))

if __name__ == "__main__":
    main()
