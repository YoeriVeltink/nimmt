from dataclasses import dataclass
import numpy as np
import jsonpickle

@dataclass
class GameState:
    num_players: int

    #Current board state
    board: np.ndarray
    scores: np.array

    # Only for debugging
    hands: np.ndarray

    # Moves taken while the agent observes the board and scores above
    moves: np.array

    def __str__(self):
        readable_hands = np.where(self.hands)[1]
        readable_hands = np.reshape(readable_hands,
                                    shape=(self.hands.shape[0], len(readable_hands)//self.hands.shape[0]))

        return (f"Board: {self.board} \n" 
                f"scores: {self.scores} \n"
                f"hands: {readable_hands} \n"
                f"moves: {self.moves}")

def write_to_disk(game_history: list[list[GameState]], rng: np.random.Generator, game_counter, budget):

    PATH_GAME = f"save_data/{budget}/game_{game_counter}.npz"
    PATH_RNG = f"save_data/{budget}/rng_{game_counter}.txt"

    np.savez(PATH_GAME, 
                boards=[game_state.board for game_state in game_history],
                scores=[game_state.scores for game_state in game_history],
                moves=[game_state.moves for game_state in game_history]
                )

    with open(PATH_RNG, 'w') as f:
        f.write(str(rng.bit_generator.state))