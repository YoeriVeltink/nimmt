import numpy as np
from game_manager import _reveal
from config import N_PLAYERS, N_OPP
from numba import njit

ROOT = 0

@njit
def montecarlo_tree_search(
                board: np.ndarray, 
                unrevealed_cards: np.array, 
                hand: np.array,
                budget: int,
                exploration: np.float64,
                rng: np.random.Generator):

    #Initialize the hands
    hand_len = len(hand)
    opponent_hands = np.full(shape=(N_OPP, hand_len), fill_value=-1)

    # Define the tree
    # A bit ugly, but since nodes are not expanded 1 at a time, 
    # number of nodes for which space is allocated can be upperbounded by 10x budget

    # Number of nodes at most budget, plus one to record the root. 
    node_to_children = np.full(shape=(budget*10+1, hand_len), fill_value=-1, dtype=np.int64)
    
    node_to_n_visits = np.zeros(shape=budget*10+1, dtype=np.int64)

    node_to_total_score = np.zeros(shape=budget*10+1, dtype=np.float64)

    node_to_card = np.full(shape=budget*10+1, fill_value=-1, dtype=np.int8)

    next_node_index = ROOT + 1

    for _ in range(budget):

        remaining_hand = set(hand.astype(np.int8))
        
        # Cards to play in the rollout in fixed order, get appended during tree traversal
        # Use numba typed init trick
        card_queue = [np.int8(x) for x in range(0)] 

        _initialize_random_hands(unrevealed_cards.copy(), opponent_hands, hand_len, rng)

        _, next_node_index = _select(node=ROOT,
                                     next_node_index=next_node_index,
                                     remaining_hand=remaining_hand,
                                     card_queue=card_queue,
                                     board=board.copy(),
                                     opponent_hands=opponent_hands,
                                     node_to_children=node_to_children,
                                     node_to_n_visits=node_to_n_visits,
                                     node_to_total_score=node_to_total_score,
                                     node_to_card=node_to_card,
                                     exploration=exploration,
                                     rng=rng)

    children = node_to_children[ROOT]
    max_visits_child_idx = np.argmax(node_to_n_visits[children])
    max_card = node_to_card[children[max_visits_child_idx]]

    return max_card

#Initializes hands array inplace
@njit
def _initialize_random_hands(unrevealed_cards: np.array, opponent_hands: np.ndarray, hand_len: int, rng: np.random.Generator):

    shuffled = rng.permutation(unrevealed_cards)
    
    opponent_hands[:] = shuffled[:(N_OPP*hand_len)].reshape(N_OPP, hand_len)

# assumes children of node have been initialized
@njit
def _ucb_children(node: np.int64, 
                  node_to_children: np.ndarray, 
                  node_to_n_visits: np.array, 
                  node_to_total_score: np.array, 
                  exploration: np.float64):
    
    log_visits = np.log(node_to_n_visits[node])
    children = node_to_children[node]

    ucb = np.full(shape=len(children), fill_value=-np.inf)
    
    for child_idx in range(len(children)):
        child = children[child_idx]

        #No initialized children can come after this, no valid ucb
        if child == -1:
            break

        if node_to_n_visits[child] == 0:
            ucb[child_idx] = np.inf
        else:
            ucb[child_idx] = (node_to_total_score[child]/node_to_n_visits[child] + 
                              np.sqrt(exploration*log_visits/node_to_n_visits[child]))
            
    return ucb

@njit
def _update_score(node: np.int64, score: np.float64, node_to_total_score: np.array, node_to_n_visits: np.array):
    node_to_total_score[node] += score
    node_to_n_visits[node] += 1

@njit
def _select(node: np.int64,
            next_node_index: np.int64,
            remaining_hand: set[np.int8],
            card_queue: list[np.int8],
            board: np.ndarray,
            opponent_hands: np.ndarray,
            node_to_children: np.ndarray, 
            node_to_n_visits: np.array,
            node_to_total_score: np.array,
            node_to_card: np.array,
            exploration: np.float64,
            rng: np.random.Generator
            ):

    if node != ROOT:
        card = node_to_card[node]
        remaining_hand.remove(card)
        card_queue.append(card)

    if not remaining_hand:
        rollout_score = _rollout(board=board, 
                                 opponent_hands=opponent_hands,
                                 card_queue=card_queue,
                                 remaining_hand=remaining_hand,
                                 rng=rng)
        
    elif np.all(node_to_children[node] == -1):
        rollout_score, next_node_index = _expand(node=node,
                                                 next_node_index=next_node_index,
                                                 remaining_hand=remaining_hand,
                                                 card_queue=card_queue,
                                                 board=board,
                                                 opponent_hands=opponent_hands,
                                                 node_to_children=node_to_children, 
                                                 node_to_n_visits=node_to_n_visits,
                                                 node_to_total_score=node_to_total_score,
                                                 node_to_card=node_to_card,
                                                 rng=rng)

    else:
        children = node_to_children[node]

        ucb_children = _ucb_children(node=node,
                                node_to_children=node_to_children,
                                node_to_n_visits=node_to_n_visits,
                                node_to_total_score=node_to_total_score,
                                exploration=exploration)

        # Index of the first child that attains max ucb
        max_child_idx = np.argmax(ucb_children)
        max_card = node_to_card[children[max_child_idx]]
        max_ucb = ucb_children[max_child_idx]

        # An unvisited child node
        if max_ucb == np.inf:

            # Rollout child
            remaining_hand.remove(max_card)
            card_queue.append(max_card)

            rollout_score = _rollout(board=board, 
                                     opponent_hands=opponent_hands,
                                     card_queue=card_queue,
                                     remaining_hand=remaining_hand,
                                     rng=rng)

            # Update child
            _update_score(node=children[max_child_idx],
                          score=rollout_score,
                          node_to_total_score=node_to_total_score,
                          node_to_n_visits=node_to_n_visits)
            
        else:
            # No unvisited children
            rollout_score, next_node_index = _select(node=children[max_child_idx], 
                                                     next_node_index=next_node_index,
                                                     remaining_hand=remaining_hand,
                                                     card_queue=card_queue,
                                                     board=board,
                                                     opponent_hands=opponent_hands,
                                                     node_to_children=node_to_children, 
                                                     node_to_n_visits=node_to_n_visits, 
                                                     node_to_total_score=node_to_total_score,
                                                     node_to_card=node_to_card,
                                                     exploration=exploration,
                                                     rng=rng
                                                     )

    # Update self
    _update_score(node=node,
                  score=rollout_score,
                  node_to_total_score=node_to_total_score,
                  node_to_n_visits=node_to_n_visits)

    return rollout_score, next_node_index

@njit
def _expand(node: np.int64,
            next_node_index: np.int64,
            remaining_hand: set[np.int8],
            card_queue: list[np.int8],
            board: np.ndarray,
            opponent_hands: np.ndarray,
            node_to_children: np.ndarray, 
            node_to_n_visits: np.array,
            node_to_total_score: np.array,
            node_to_card: np.array,
            rng: np.random.Generator):

    children = np.full(shape=node_to_children.shape[1], fill_value=-1, dtype=np.int64)

    child_idx = 0
    for card in remaining_hand:
        node_to_card[next_node_index] = card
        children[child_idx] = next_node_index
        
        child_idx += 1
        next_node_index += 1

    node_to_children[node] = children

    # Rollout the first child
    child_card = node_to_card[children[0]]
    remaining_hand.remove(child_card)
    card_queue.append(child_card)

    rollout_score = _rollout(board=board, 
                                opponent_hands=opponent_hands,
                                card_queue=card_queue,
                                remaining_hand=remaining_hand,
                                rng=rng)

    # Update the first child
    _update_score(node=children[0],
                  score=rollout_score,
                  node_to_total_score=node_to_total_score,
                  node_to_n_visits=node_to_n_visits)
    
    return rollout_score, next_node_index

@njit
def _rollout(board, opponent_hands, card_queue, remaining_hand, rng: np.random.Generator):

    shuffled_remaining_hand = rng.permutation(np.array(list(remaining_hand)))

    full_planning = np.concatenate((np.array(card_queue), shuffled_remaining_hand))

    scores = np.zeros(N_PLAYERS)
    hand_len = len(opponent_hands[0])

    for i in range(hand_len):
    
        cards_played = np.full(N_PLAYERS, -1)

        for j in range(N_PLAYERS):

            if j == 0:
                card = full_planning[i]
            else:
                card = opponent_hands[j-1][i]

            cards_played[j] = card

        _reveal(board, scores, cards_played)

    return -scores[0]