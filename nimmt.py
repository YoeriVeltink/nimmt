from game_manager import GameState, play_game
from game_state import write_to_disk
from players.heuristics_player import HeuristicsPlayer
from players.random_player import RandomPlayer
from players.highest_player import HighestPlayer
from players.montecarlo_player import MontecarloPlayer
from players.mcts_player import MCTSPlayer
import numpy as np
from config import N_OPP, N_PLAYERS, N_INITIAL_CARDS

def main():

    BUDGET = 1000
    rng = np.random.default_rng(seed=42)
    scores_across = []
    cards = np.arange(104, dtype=np.uint8)+1

    S = 200_000
    for i in range(S):
        rng.shuffle(cards)
        game_history = play_game(initial_hands=cards[:40].reshape(N_PLAYERS, N_INITIAL_CARDS),
                        initial_board_cards=cards[40:44],
                        depths=np.ones(N_PLAYERS, dtype=np.uint8),
                        scores=np.zeros(N_PLAYERS, dtype=np.uint16),
                        players=[MCTSPlayer(budget=BUDGET, rng=rng),
                                 MCTSPlayer(budget=BUDGET, rng=rng),
                                 MCTSPlayer(budget=BUDGET, rng=rng),
                                 MCTSPlayer(budget=BUDGET, rng=rng)
                                 ]
                        )

        scores_across.append(game_history[-1].scores)
        print(f"{i+1}/{S}", game_history[-1].scores)
        write_to_disk(game_history, rng=rng, game_counter=i, budget=BUDGET)

    print(np.mean(scores_across, axis=0), np.std(scores_across, axis=0))
    print("Winrate:",np.sum((np.argmin(scores_across, axis=1)==0))/len(scores_across))

if __name__ == "__main__":
    main()
