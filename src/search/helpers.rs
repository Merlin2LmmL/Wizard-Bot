use super::thread_state::SearchState;
use super::MAX_MATE_PLY;
use crate::bitboard::*;
use crate::eval::MATE_SCORE;
use crate::position::*;
use crate::zobrist;

pub(crate) fn score_to_tt(score: i32, ply: i32) -> i32 {
    if score >= MATE_SCORE - MAX_MATE_PLY {
        score + ply
    } else if score <= -(MATE_SCORE - MAX_MATE_PLY) {
        score - ply
    } else {
        score
    }
}

pub(crate) fn score_from_tt(score: i32, ply: i32) -> i32 {
    if score >= MATE_SCORE - MAX_MATE_PLY {
        score - ply
    } else if score <= -(MATE_SCORE - MAX_MATE_PLY) {
        score + ply
    } else {
        score
    }
}

pub fn is_insufficient_material(pos: &Position) -> bool {
    let heavy = [PieceType::Pawn, PieceType::Rook, PieceType::Queen];
    if heavy.iter().any(|&pt| pos.pieces[0][pt as usize] | pos.pieces[1][pt as usize] != 0) {
        return false;
    }
    let total_pieces: u32 = (0..2)
        .map(|c| (0..6).map(|pt| popcount(pos.pieces[c][pt])).sum::<u32>())
        .sum();
    if total_pieces == 2 {
        return true;
    }
    if total_pieces == 3 {
        for c in 0..2 {
            if popcount(pos.pieces[c][PieceType::Bishop as usize]) == 1
                || popcount(pos.pieces[c][PieceType::Knight as usize]) == 1
            {
                return true;
            }
        }
        return false;
    }
    // all non-king pieces are bishops, same color square
    let mut all_bishops = true;
    let mut bishop_count = 0i32;
    let mut color_sum = 0i32;
    for c in 0..2 {
        for pt in 0..6 {
            let bb = pos.pieces[c][pt];
            if pt == PieceType::King as usize {
                continue;
            }
            if bb != 0 {
                if pt != PieceType::Bishop as usize {
                    all_bishops = false;
                } else {
                    let mut b = bb;
                    while b != 0 {
                        let s = pop_lsb(&mut b);
                        bishop_count += 1;
                        color_sum += ((rank_of(s) + file_of(s)) % 2) as i32;
                    }
                }
            }
        }
    }
    if all_bishops && bishop_count > 0 && (color_sum == 0 || color_sum == bishop_count) {
        return true;
    }
    false
}

/// Every move of a piece other than a pawn, keyed by how it changes the
/// hash, in a cuckoo table so a lookup takes two probes at most.
struct Cycles {
    keys: [u64; 8192],
    squares: [(u8, u8); 8192],
}

fn slots(key: u64) -> [usize; 2] {
    [(key >> 32) as usize & 8191, (key >> 48) as usize & 8191]
}

fn cycles() -> &'static Cycles {
    static TABLE: std::sync::OnceLock<Box<Cycles>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = Box::new(Cycles { keys: [0; 8192], squares: [(0, 0); 8192] });
        let pieces = [PieceType::Knight, PieceType::Bishop, PieceType::Rook, PieceType::Queen, PieceType::King];
        for color in [Color::White, Color::Black] {
            for piece in pieces {
                for a in 0..64u8 {
                    let reach = match piece {
                        PieceType::Knight => knight_attacks(a),
                        PieceType::Bishop => bishop_attacks(a, 0),
                        PieceType::Rook => rook_attacks(a, 0),
                        PieceType::Queen => bishop_attacks(a, 0) | rook_attacks(a, 0),
                        _ => king_attacks(a),
                    };
                    for b in a + 1..64 {
                        if reach & bit(b) == 0 {
                            continue;
                        }
                        let mut key = zobrist::piece_key(color, piece, a) ^ zobrist::piece_key(color, piece, b) ^ zobrist::side_key();
                        let mut squares = (a, b);
                        let mut slot = slots(key)[0];
                        loop {
                            std::mem::swap(&mut t.keys[slot], &mut key);
                            std::mem::swap(&mut t.squares[slot], &mut squares);
                            if key == 0 {
                                break;
                            }
                            let [first, second] = slots(key);
                            slot = if slot == first { second } else { first };
                        }
                    }
                }
            }
        }
        t
    })
}

/// Can the side to move go back to a position of this search line with one
/// move? Then it has at least a draw.
pub(crate) fn upcoming_repetition(pos: &Position, state: &SearchState) -> bool {
    let stack = &state.local.rep_stack;
    let len = stack.len();
    let start = len.saturating_sub(pos.halfmove_clock as usize).max(state.local.rep_root);
    let table = cycles();
    let mut back = 3;
    while back <= len && len - back >= start {
        let diff = pos.zobrist_key ^ stack[len - back];
        for slot in slots(diff) {
            if table.keys[slot] == diff {
                let (a, b) = table.squares[slot];
                // the piece can stand on either square and has to be ours: the
                // two keys also differ by one move when the opponent made it
                let ours = pos.piece_at(a).or(pos.piece_at(b)).is_some_and(|(color, _)| color == pos.side_to_move);
                if ours && ray_between(a, b) & pos.occ_all == 0 {
                    return true;
                }
            }
        }
        back += 2;
    }
    false
}

/// Draw by insufficient material, fifty-move rule or repetition. Needs no
/// move list, so callers can test it before generating moves.
pub(crate) fn draw_score(pos: &Position, state: &SearchState) -> Option<i32> {
    if is_insufficient_material(pos) {
        return Some(0);
    }
    if pos.halfmove_clock >= 100 || state.is_search_repetition(pos.zobrist_key, pos.halfmove_clock) {
        let contempt = super::CONTEMPT.load(std::sync::atomic::Ordering::Relaxed);
        let mut score = if pos.side_to_move.idx() == state.local.root_stm { -contempt } else { contempt };
        if super::params::DRAW_JITTER.get() != 0 {
            // +-1 by node count: with one fixed draw value the search tends
            // to settle for the first repetition it finds
            score += (state.local.nodes & 2) as i32 - 1;
        }
        return Some(score);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::generate_legal_moves;

    /// The same question answered by trying every move.
    fn by_playing(pos: &mut Position, state: &SearchState) -> bool {
        let stack = &state.local.rep_stack;
        let len = stack.len();
        let start = len.saturating_sub(pos.halfmove_clock as usize).max(state.local.rep_root);
        let mut list = MoveList::new();
        generate_legal_moves(pos, &mut list);
        list.as_slice().iter().any(|&m| {
            if m.piece() == PieceType::Pawn || m.flag().is_capture() {
                return false;
            }
            pos.make_move(m);
            let found = (start..len).any(|i| (len - i) % 2 == 1 && len - i >= 3 && stack[i] == pos.zobrist_key);
            pos.unmake_move(m);
            found
        })
    }

    #[test]
    fn upcoming_repetition_agrees_with_playing_the_moves() {
        let mut state = SearchState::new();
        let mut seed = 0x2545F4914F6CDD1Du64;
        let (mut checked, mut found) = (0, 0);
        for game in 0..20000 {
            let fen = ["4k3/8/8/8/8/8/8/RN2K3 w - - 0 1", "r3k3/1b6/8/8/8/8/6B1/4K2Q w - - 0 1", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"][game % 3];
            let mut pos = Position::from_fen(fen).unwrap();
            state.local.rep_stack.clear();
            state.local.rep_root = 0;
            for _ in 0..30 {
                let got = upcoming_repetition(&pos, &state);
                assert_eq!(got, by_playing(&mut pos, &state), "halfmove {} stack {}", pos.halfmove_clock, state.local.rep_stack.len());
                checked += 1;
                found += got as u32;
                let mut list = MoveList::new();
                generate_legal_moves(&pos, &mut list);
                if list.count == 0 {
                    break;
                }
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                state.push_rep(pos.zobrist_key);
                pos.make_move(list.as_slice()[seed as usize % list.count as usize]);
            }
        }
        println!("{found} of {checked} positions could repeat");
        assert!(found > 100);
    }
}
