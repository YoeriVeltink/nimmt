from game_manager import GameState, play_game
from game_state import write_to_disk
from players.heuristics_player import HeuristicsPlayer
from players.random_player import RandomPlayer
from players.highest_player import HighestPlayer
from players.montecarlo_player import MontecarloPlayer
from players.mcts_player import MCTSPlayer
import numpy as np
from config import N_OPP, N_PLAYERS, N_INITIAL_CARDS
from helper import find_last_saved_simulation

def main():

    BUDGET = 1000

    #Target number of simulations saved
    S = 2000

    rng = np.random.default_rng(seed=42)
    scores_across = []
    cards = np.arange(104, dtype=np.uint8)+1

    path, last_game_counter, saved_rng_state = find_last_saved_simulation(BUDGET)
    start = last_game_counter + 1

    # If there was a saved rng bitgenerator state, restore it
    if saved_rng_state is not None: 
        rng.bit_generator.state = saved_rng_state

    if S <= last_game_counter:
        raise ValueError("The desired amount of simulations is smaller than the amount currently saved.")

    for game_counter in range(start, S+1):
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
        print(f"{game_counter}/{S}", game_history[-1].scores)
        write_to_disk(path=path, game_counter=game_counter, game_history=game_history, rng=rng)

    print(np.mean(scores_across, axis=0), np.std(scores_across, axis=0))
    print("Winrate:",np.sum((np.argmin(scores_across, axis=1)==0))/len(scores_across))

if __name__ == "__main__":
    main()
