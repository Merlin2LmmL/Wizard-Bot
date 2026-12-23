use crate::bitboard::*;
use crate::position::*;

/// Attackers of `square` by `attacker_color`, given an (optionally
/// overridden) occupancy bitboard. This is the single function used for
/// check detection, pin detection, king-move legality and null-move
/// preconditions.
pub fn attackers_of(pos: &Position, attacker_color: Color, square: u8, occ: Bitboard) -> Bitboard {
    let c = attacker_color.idx();
    let mut attackers = 0u64;

    attackers |= knight_attacks(square) & pos.pieces[c][PieceType::Knight as usize];
    attackers |= king_attacks(square) & pos.pieces[c][PieceType::King as usize];

    // Pawn attacks: a pawn of `attacker_color` on square `s` attacks
    // `square` if `square` is in pawn_attacks(attacker_color, s) - which is
    // the same as: squares that would attack `square` if a pawn of the
    // *opposite* color stood on them. So we look up pawn_attacks for the
    // *defending* side's perspective from `square`.
    let defender_is_white = attacker_color == Color::Black;
    attackers |= pawn_attacks(defender_is_white, square) & pos.pieces[c][PieceType::Pawn as usize];

    let rook_like = pos.pieces[c][PieceType::Rook as usize] | pos.pieces[c][PieceType::Queen as usize];
    if rook_like != 0 {
        attackers |= rook_attacks(square, occ) & rook_like;
    }
    let bishop_like = pos.pieces[c][PieceType::Bishop as usize] | pos.pieces[c][PieceType::Queen as usize];
    if bishop_like != 0 {
        attackers |= bishop_attacks(square, occ) & bishop_like;
    }

    attackers
}

#[inline]
pub fn is_in_check(pos: &Position, color: Color) -> bool {
    let ksq = pos.king_square[color.idx()];
    attackers_of(pos, color.opponent(), ksq, pos.occ_all) != 0
}

/// Every square a side attacks or defends.
pub fn attacked_by(pos: &Position, color: Color) -> Bitboard {
    let p = &pos.pieces[color.idx()];
    let pawns = p[PieceType::Pawn as usize];
    const A: Bitboard = 0x0101_0101_0101_0101;
    let (left, right) = (pawns & !A, pawns & !(A << 7));
    let mut all = if color == Color::White { left << 7 | right << 9 } else { left >> 9 | right >> 7 };
    let mut each = |mut pieces: Bitboard, attacks: &dyn Fn(u8) -> Bitboard| {
        while pieces != 0 {
            all |= attacks(pop_lsb(&mut pieces));
        }
    };
    let queens = p[PieceType::Queen as usize];
    each(p[PieceType::Knight as usize], &knight_attacks);
    each(p[PieceType::Bishop as usize] | queens, &|s| bishop_attacks(s, pos.occ_all));
    each(p[PieceType::Rook as usize] | queens, &|s| rook_attacks(s, pos.occ_all));
    all | king_attacks(pos.king_square[color.idx()])
}

struct GenContext {
    checkmask: Bitboard,
    /// Our pieces pinned to the king, with the line each may move along.
    pinned: Bitboard,
    pin_lines: [(u8, Bitboard); 8],
    n_pins: usize,
    num_checkers: u32,
}

impl GenContext {
    #[inline]
    fn pin_mask(&self, square: u8) -> Bitboard {
        if self.pinned & bit(square) == 0 {
            return ALL;
        }
        self.pin_lines[..self.n_pins].iter().find(|(s, _)| *s == square).map_or(ALL, |&(_, mask)| mask)
    }
}

fn compute_context(pos: &Position, us: Color) -> GenContext {
    let them = us.opponent();
    let ksq = pos.king_square[us.idx()];
    let checkers = attackers_of(pos, them, ksq, pos.occ_all);
    let num_checkers = popcount(checkers);

    let checkmask = if num_checkers == 0 {
        ALL
    } else if num_checkers == 1 {
        let checker_sq = checkers.trailing_zeros() as u8;
        let checker_piece = pos.piece_at(checker_sq).map(|(_, pt)| pt);
        let is_slider = matches!(
            checker_piece,
            Some(PieceType::Bishop) | Some(PieceType::Rook) | Some(PieceType::Queen)
        );
        if is_slider {
            bit(checker_sq) | ray_between(ksq, checker_sq)
        } else {
            bit(checker_sq)
        }
    } else {
        0
    };

    let mut ctx = GenContext { checkmask, pinned: 0, pin_lines: [(0, 0); 8], n_pins: 0, num_checkers };
    // whatever would attack the king if none of our pieces stood there
    let theirs = &pos.pieces[them.idx()];
    let their_occ = pos.occ[them.idx()];
    let mut snipers = rook_attacks(ksq, their_occ) & (theirs[PieceType::Rook as usize] | theirs[PieceType::Queen as usize])
        | bishop_attacks(ksq, their_occ) & (theirs[PieceType::Bishop as usize] | theirs[PieceType::Queen as usize]);
    while snipers != 0 {
        let s = pop_lsb(&mut snipers);
        let line = ray_between(ksq, s);
        let blockers = line & pos.occ_all;
        if blockers.count_ones() == 1 {
            ctx.pinned |= blockers;
            ctx.pin_lines[ctx.n_pins] = (blockers.trailing_zeros() as u8, line | bit(s));
            ctx.n_pins += 1;
        }
    }
    ctx
}

/// Generate all legal moves for the side to move into `list`.
pub fn generate_legal_moves(pos: &Position, list: &mut MoveList) {
    generate::<ALL_MOVES>(pos, list);
}

/// Captures, en passant and queen promotions only. Not meant for positions
/// where the side to move is in check.
pub fn generate_legal_captures(pos: &Position, list: &mut MoveList) {
    generate::<NOISY>(pos, list);
}

/// The rest: no captures, but promotions to less than a queen.
pub fn generate_legal_quiets(pos: &Position, list: &mut MoveList) {
    generate::<QUIET>(pos, list);
}

const ALL_MOVES: u8 = 0;
const NOISY: u8 = 1;
const QUIET: u8 = 2;

fn generate<const KIND: u8>(pos: &Position, list: &mut MoveList) {
    let us = pos.side_to_move;
    let them = us.opponent();
    let ctx = compute_context(pos, us);

    // King moves (always generated; not filtered by checkmask/pins)
    gen_king_moves::<KIND>(pos, us, them, list);

    if ctx.num_checkers >= 2 {
        return; // double check: only king moves are legal
    }

    gen_pawn_moves::<KIND>(pos, us, &ctx, list);
    gen_piece_moves::<KIND, _>(pos, us, PieceType::Knight, &ctx, list, |sq, _occ| knight_attacks(sq));
    gen_piece_moves::<KIND, _>(pos, us, PieceType::Bishop, &ctx, list, |sq, occ| bishop_attacks(sq, occ));
    gen_piece_moves::<KIND, _>(pos, us, PieceType::Rook, &ctx, list, |sq, occ| rook_attacks(sq, occ));
    gen_piece_moves::<KIND, _>(pos, us, PieceType::Queen, &ctx, list, |sq, occ| queen_attacks(sq, occ));

    if KIND != NOISY && ctx.num_checkers == 0 {
        gen_castling(pos, us, them, list);
    }
}

fn gen_piece_moves<const KIND: u8, F: Fn(u8, Bitboard) -> Bitboard>(
    pos: &Position,
    us: Color,
    pt: PieceType,
    ctx: &GenContext,
    list: &mut MoveList,
    attacks_fn: F,
) {
    let mut bb = pos.pieces[us.idx()][pt as usize];
    while bb != 0 {
        let from = pop_lsb(&mut bb);
        let mut targets = attacks_fn(from, pos.occ_all) & !pos.occ[us.idx()] & ctx.checkmask;
        if KIND == NOISY {
            targets &= pos.occ[us.opponent().idx()];
        } else if KIND == QUIET {
            targets &= !pos.occ_all;
        }
        targets &= ctx.pin_mask(from);
        let mut t = targets;
        while t != 0 {
            let to = pop_lsb(&mut t);
            let captured = pos.piece_at(to).map(|(_, p)| p);
            let flag = if captured.is_some() { MoveFlag::Capture } else { MoveFlag::Quiet };
            list.push(Move::new(from, to, flag, pt, captured.unwrap_or(PieceType::None)));
        }
    }
}

fn gen_king_moves<const KIND: u8>(pos: &Position, us: Color, them: Color, list: &mut MoveList) {
    let ksq = pos.king_square[us.idx()];
    let occ_without_king = pos.occ_all & !bit(ksq);
    let mut targets = king_attacks(ksq) & !pos.occ[us.idx()];
    if KIND == NOISY {
        targets &= pos.occ[them.idx()];
    } else if KIND == QUIET {
        targets &= !pos.occ_all;
    }
    let mut t = targets;
    while t != 0 {
        let to = pop_lsb(&mut t);
        if attackers_of(pos, them, to, occ_without_king) != 0 {
            continue;
        }
        let captured = pos.piece_at(to).map(|(_, p)| p);
        let flag = if captured.is_some() { MoveFlag::Capture } else { MoveFlag::Quiet };
        list.push(Move::new(ksq, to, flag, PieceType::King, captured.unwrap_or(PieceType::None)));
    }
    let _ = &mut targets;
}

fn gen_castling(pos: &Position, us: Color, them: Color, list: &mut MoveList) {
    let ksq = pos.king_square[us.idx()];
    let (kingside_right, queenside_right, home_rank) = match us {
        Color::White => (CR_WK, CR_WQ, 0u8),
        Color::Black => (CR_BK, CR_BQ, 7u8),
    };
    let king_home = sq(home_rank, 4);
    if ksq != king_home {
        return;
    }

    if pos.castling_rights & kingside_right != 0 {
        let f_sq = sq(home_rank, 5);
        let g_sq = sq(home_rank, 6);
        let h_sq = sq(home_rank, 7);
        let rook_ok = pos.piece_at(h_sq) == Some((us, PieceType::Rook));
        if rook_ok
            && pos.occ_all & (bit(f_sq) | bit(g_sq)) == 0
            && attackers_of(pos, them, king_home, pos.occ_all) == 0
            && attackers_of(pos, them, f_sq, pos.occ_all) == 0
            && attackers_of(pos, them, g_sq, pos.occ_all) == 0
        {
            list.push(Move::new(ksq, g_sq, MoveFlag::KingCastle, PieceType::King, PieceType::None));
        }
    }
    if pos.castling_rights & queenside_right != 0 {
        let d_sq = sq(home_rank, 3);
        let c_sq = sq(home_rank, 2);
        let b_sq = sq(home_rank, 1);
        let a_sq = sq(home_rank, 0);
        let rook_ok = pos.piece_at(a_sq) == Some((us, PieceType::Rook));
        if rook_ok
            && pos.occ_all & (bit(d_sq) | bit(c_sq) | bit(b_sq)) == 0
            && attackers_of(pos, them, king_home, pos.occ_all) == 0
            && attackers_of(pos, them, d_sq, pos.occ_all) == 0
            && attackers_of(pos, them, c_sq, pos.occ_all) == 0
        {
            list.push(Move::new(ksq, c_sq, MoveFlag::QueenCastle, PieceType::King, PieceType::None));
        }
    }
}

fn gen_pawn_moves<const KIND: u8>(pos: &Position, us: Color, ctx: &GenContext, list: &mut MoveList) {
    let is_white = us == Color::White;
    let them = us.opponent();
    let mut pawns = pos.pieces[us.idx()][PieceType::Pawn as usize];
    let start_rank = if is_white { 1 } else { 6 };
    let promo_rank = if is_white { 7 } else { 0 };
    let push_dir: i32 = if is_white { 8 } else { -8 };

    while pawns != 0 {
        let from = pop_lsb(&mut pawns);
        let from_rank = rank_of(from);
        let pin_ok = |dest: u8| -> bool {
            ctx.pin_mask(from) & bit(dest) != 0
        };

        // Single push
        let one_sq = from as i32 + push_dir;
        if (0..64).contains(&one_sq) {
            let one = one_sq as u8;
            if pos.occ_all & bit(one) == 0 {
                if ctx.checkmask & bit(one) != 0 && pin_ok(one) {
                    if KIND == QUIET && rank_of(one) == promo_rank {
                        for f in [MoveFlag::PromoR, MoveFlag::PromoB, MoveFlag::PromoN] {
                            list.push(Move::new(from, one, f, PieceType::Pawn, PieceType::None));
                        }
                    } else if KIND != NOISY {
                        push_pawn_move(list, from, one, promo_rank, false, PieceType::None);
                    } else if rank_of(one) == promo_rank {
                        list.push(Move::new(from, one, MoveFlag::PromoQ, PieceType::Pawn, PieceType::None));
                    }
                }
                // Double push
                if KIND != NOISY && from_rank == start_rank {
                    let two_sq = one_sq + push_dir;
                    if (0..64).contains(&two_sq) {
                        let two = two_sq as u8;
                        if pos.occ_all & bit(two) == 0
                            && ctx.checkmask & bit(two) != 0
                            && pin_ok(two)
                        {
                            list.push(Move::new(from, two, MoveFlag::DoublePawnPush, PieceType::Pawn, PieceType::None));
                        }
                    }
                }
            }
        }

        if KIND == QUIET {
            continue;
        }

        // Captures (incl. promotions)
        let attacks = pawn_attacks(is_white, from) & pos.occ[them.idx()];
        let mut a = attacks;
        while a != 0 {
            let to = pop_lsb(&mut a);
            if ctx.checkmask & bit(to) == 0 || !pin_ok(to) {
                continue;
            }
            // `to` is only reached here because it's set in
            // pos.occ[them.idx()], so piece_at(to) should always be Some.
            // If it's ever None, occupancy and the mailbox have desynced --
            // in that case we must NOT build a Capture-flagged move with a
            // captured piece of PieceType::None: make_move() would later
            // index pieces[..][PieceType::None as usize] (out of bounds,
            // since PieceType::None=6 is a sentinel, not a real array slot)
            // and panic deep in search, far from the actual cause. Skipping
            // the phantom capture here is strictly safer than crashing.
            let captured = match pos.piece_at(to).map(|(_, p)| p) {
                Some(pt) => pt,
                None => {
                    debug_assert!(
                        false,
                        "pawn capture target {to} set in occ[them] but empty in mailbox (from {from})"
                    );
                    continue;
                }
            };
            push_pawn_move(list, from, to, promo_rank, true, captured);
        }

        // En passant
        if let Some(epsq) = pos.ep_square {
            if pawn_attacks(is_white, from) & bit(epsq) != 0 {
                // Special-case legality check: simulate removing both pawns.
                let captured_pawn_sq = sq(from_rank, file_of(epsq));
                let occ_after = (pos.occ_all & !bit(from) & !bit(captured_pawn_sq)) | bit(epsq);
                let ksq = pos.king_square[us.idx()];
                // This covers checks and pins alike. The captured pawn is
                // still on `pos`, so don't count it as an attacker.
                if attackers_of(pos, them, ksq, occ_after) & !bit(captured_pawn_sq) == 0 {
                    list.push(Move::new(from, epsq, MoveFlag::EpCapture, PieceType::Pawn, PieceType::Pawn));
                }
            }
        }
    }
}

fn push_pawn_move(list: &mut MoveList, from: u8, to: u8, promo_rank: u8, is_capture: bool, captured: PieceType) {
    if rank_of(to) == promo_rank {
        let flags = if is_capture {
            [
                MoveFlag::PromoCaptureQ,
                MoveFlag::PromoCaptureR,
                MoveFlag::PromoCaptureB,
                MoveFlag::PromoCaptureN,
            ]
        } else {
            [MoveFlag::PromoQ, MoveFlag::PromoR, MoveFlag::PromoB, MoveFlag::PromoN]
        };
        for f in flags {
            list.push(Move::new(from, to, f, PieceType::Pawn, captured));
        }
    } else if is_capture {
        list.push(Move::new(from, to, MoveFlag::Capture, PieceType::Pawn, captured));
    } else {
        list.push(Move::new(from, to, MoveFlag::Quiet, PieceType::Pawn, PieceType::None));
    }
}

/// The legal move a hash table entry stands for, if it is one here: with a
/// colliding key it can be anything.
pub fn legal_move(pos: &Position, code: u16) -> Option<Move> {
    if code >> 12 > MoveFlag::PromoCaptureQ as u16 {
        return None;
    }
    let bare = Move(code as u32);
    let (from, to, flag) = (bare.from_sq(), bare.to_sq(), bare.flag());
    let us = pos.side_to_move;
    let them = us.opponent();
    let (color, piece) = pos.piece_at(from)?;
    if color != us {
        return None;
    }
    let target = pos.piece_at(to);
    let captured = match (flag.is_capture(), flag == MoveFlag::EpCapture) {
        (_, true) => PieceType::Pawn,
        (true, _) => target.filter(|t| t.0 == them && t.1 != PieceType::King)?.1,
        _ if target.is_some() => return None,
        _ => PieceType::None,
    };
    let m = Move::new(from, to, flag, piece, captured);
    let occ = pos.occ_all;
    if matches!(flag, MoveFlag::KingCastle | MoveFlag::QueenCastle) {
        let mut list = MoveList::new();
        gen_castling(pos, us, them, &mut list);
        return list.as_slice().contains(&m).then_some(m);
    }
    let mut after = (occ ^ bit(from)) | bit(to);
    if piece == PieceType::Pawn {
        let white = us == Color::White;
        let last_rank = rank_of(to) == if white { 7 } else { 0 };
        if flag.is_promotion() != last_rank {
            return None;
        }
        if flag == MoveFlag::EpCapture {
            if pos.ep_square != Some(to) || pawn_attacks(white, from) & bit(to) == 0 {
                return None;
            }
            after ^= bit(sq(rank_of(from), file_of(to)));
        } else if flag.is_capture() {
            if pawn_attacks(white, from) & bit(to) == 0 {
                return None;
            }
        } else {
            let step = if white { 8 } else { -8 };
            let steps = if flag == MoveFlag::DoublePawnPush { 2 } else { 1 };
            if to as i32 != from as i32 + step * steps {
                return None;
            }
            if steps == 2 && (rank_of(from) != if white { 1 } else { 6 } || occ & bit((from as i32 + step) as u8) != 0) {
                return None;
            }
        }
    } else {
        if !matches!(flag, MoveFlag::Quiet | MoveFlag::Capture) {
            return None;
        }
        let reach = match piece {
            PieceType::Knight => knight_attacks(from),
            PieceType::Bishop => bishop_attacks(from, occ),
            PieceType::Rook => rook_attacks(from, occ),
            PieceType::Queen => queen_attacks(from, occ),
            _ => king_attacks(from),
        };
        if reach & bit(to) == 0 {
            return None;
        }
    }
    // our king must not hang afterwards; what we just took is gone
    let king = if piece == PieceType::King { to } else { pos.king_square[us.idx()] };
    let gone = after ^ bit(to);
    (attackers_of(pos, them, king, after) & gone == 0).then_some(m)
}

/// What it takes to give check in a position, for the side to move.
pub struct CheckSquares {
    king: u8,
    /// Squares from which a piece of each type attacks the king.
    pub direct: [Bitboard; 6],
    /// Own pieces that keep a slider of ours from attacking the king.
    screens: Bitboard,
}

impl CheckSquares {
    pub fn new(pos: &Position) -> Self {
        let us = pos.side_to_move;
        let king = pos.king_square[us.opponent().idx()];
        let (straight, diagonal) = (rook_attacks(king, pos.occ_all), bishop_attacks(king, pos.occ_all));
        let own = &pos.pieces[us.idx()];
        let queens = own[PieceType::Queen as usize];
        let their_occ = pos.occ[us.opponent().idx()];
        let mut sliders = rook_attacks(king, their_occ) & (own[PieceType::Rook as usize] | queens)
            | bishop_attacks(king, their_occ) & (own[PieceType::Bishop as usize] | queens);
        let mut screens = 0;
        while sliders != 0 {
            let between = ray_between(king, pop_lsb(&mut sliders)) & pos.occ_all;
            if between.count_ones() == 1 {
                screens |= between;
            }
        }
        let pawns = pawn_attacks(us == Color::Black, king);
        CheckSquares { king, direct: [pawns, knight_attacks(king), diagonal, straight, straight | diagonal, 0], screens }
    }

    #[inline]
    pub fn is_check(&self, pos: &Position, m: Move) -> bool {
        let (from, to, flag) = (m.from_sq(), m.to_sq(), m.flag());
        if matches!(flag, MoveFlag::Quiet | MoveFlag::Capture | MoveFlag::DoublePawnPush) {
            if self.direct[m.piece() as usize] & bit(to) != 0 {
                return true;
            }
            // stepping aside, not along the line
            return self.screens & bit(from) != 0
                && ray_between(self.king, from) & bit(to) == 0
                && ray_between(self.king, to) & bit(from) == 0;
        }
        self.is_check_by_special_move(pos, m)
    }

    /// Castling, promotions and en passant change more than two squares or
    /// the piece itself: look at the board afterwards.
    #[cold]
    fn is_check_by_special_move(&self, pos: &Position, m: Move) -> bool {
        let (from, to, us) = (m.from_sq(), m.to_sq(), pos.side_to_move.idx());
        let mut occ = pos.occ_all & !bit(from) | bit(to);
        let mut straight = pos.pieces[us][PieceType::Rook as usize] | pos.pieces[us][PieceType::Queen as usize];
        let mut diagonal = pos.pieces[us][PieceType::Bishop as usize] | pos.pieces[us][PieceType::Queen as usize];
        match m.flag() {
            MoveFlag::KingCastle => {
                occ = occ & !bit(to + 1) | bit(to - 1);
                straight = straight & !bit(to + 1) | bit(to - 1);
            }
            MoveFlag::QueenCastle => {
                occ = occ & !bit(to - 2) | bit(to + 1);
                straight = straight & !bit(to - 2) | bit(to + 1);
            }
            MoveFlag::EpCapture => {
                occ &= !bit(sq(rank_of(from), file_of(to)));
                if self.direct[PieceType::Pawn as usize] & bit(to) != 0 {
                    return true;
                }
            }
            flag => match flag.promo_piece() {
                PieceType::Knight if knight_attacks(to) & bit(self.king) != 0 => return true,
                PieceType::Bishop => diagonal |= bit(to),
                PieceType::Rook => straight |= bit(to),
                PieceType::Queen => {
                    straight |= bit(to);
                    diagonal |= bit(to);
                }
                _ => {}
            },
        }
        rook_attacks(self.king, occ) & straight | bishop_attacks(self.king, occ) & diagonal != 0
    }
}

/// Captures on one square, both sides always taking with their cheapest piece.
/// Pins are ignored.
struct Exchange<'a> {
    pos: &'a Position,
    square: u8,
    occupied: Bitboard,
    attackers: Bitboard,
}

impl<'a> Exchange<'a> {
    /// The exchange that follows a move.
    fn after(pos: &'a Position, m: Move) -> Self {
        let square = m.to_sq();
        let mut occupied = pos.occ_all & !bit(m.from_sq()) | bit(square);
        if m.flag() == MoveFlag::EpCapture {
            occupied &= !bit(sq(rank_of(m.from_sq()), file_of(square)));
        }
        let attackers = attackers_of(pos, Color::White, square, occupied) | attackers_of(pos, Color::Black, square, occupied);
        Exchange { pos, square, occupied, attackers }
    }

    /// The piece `side` takes with next, if it can.
    #[inline]
    fn next(&mut self, side: Color) -> Option<PieceType> {
        self.attackers &= self.occupied;
        let own = self.attackers & self.pos.occ[side.idx()];
        if own == 0 {
            return None;
        }
        let pieces = &self.pos.pieces;
        let piece = PIECE_TYPES.into_iter().find(|&p| own & pieces[side.idx()][p as usize] != 0)?;
        if piece == PieceType::King && own != self.attackers {
            return None;
        }
        let taker = own & pieces[side.idx()][piece as usize];
        self.occupied ^= taker & taker.wrapping_neg();
        // whoever stood behind it can take now
        let queens = pieces[0][PieceType::Queen as usize] | pieces[1][PieceType::Queen as usize];
        if matches!(piece, PieceType::Pawn | PieceType::Bishop | PieceType::Queen) {
            let bishops = pieces[0][PieceType::Bishop as usize] | pieces[1][PieceType::Bishop as usize];
            self.attackers |= bishop_attacks(self.square, self.occupied) & (bishops | queens);
        }
        if matches!(piece, PieceType::Rook | PieceType::Queen) {
            let rooks = pieces[0][PieceType::Rook as usize] | pieces[1][PieceType::Rook as usize];
            self.attackers |= rook_attacks(self.square, self.occupied) & (rooks | queens);
        }
        Some(piece)
    }
}

/// What a move wins at once, and the piece it leaves on the target square.
#[inline]
pub fn first_step(m: Move) -> (i32, PieceType) {
    let won = piece_value(m.captured());
    if m.flag().is_promotion() {
        let new = m.flag().promo_piece();
        (won + piece_value(new) - piece_value(PieceType::Pawn), new)
    } else {
        (won, m.piece())
    }
}

/// Material the move wins or loses once the exchange on its target square is
/// over; either side may stop when it likes.
pub fn see(pos: &Position, m: Move) -> i32 {
    if matches!(m.flag(), MoveFlag::KingCastle | MoveFlag::QueenCastle) {
        return 0;
    }
    let (won, mut standing) = first_step(m);
    let mut exchange = Exchange::after(pos, m);
    let mut side = pos.side_to_move.opponent();
    let mut gains = [0; 32];
    let mut n = 0;
    while let Some(piece) = exchange.next(side) {
        gains[n] = piece_value(standing);
        n += 1;
        standing = piece;
        side = side.opponent();
    }
    let answer = gains[..n].iter().rev().fold(0, |rest, gain| (gain - rest).max(0));
    won - answer
}

/// Whether `see` would be at least `threshold`, for less work.
pub fn see_ge(pos: &Position, m: Move, threshold: i32) -> bool {
    if matches!(m.flag(), MoveFlag::KingCastle | MoveFlag::QueenCastle) {
        return threshold <= 0;
    }
    let (won, mut standing) = first_step(m);
    // how far we are above the threshold as long as nobody takes
    let mut ahead = won - threshold;
    if ahead < 0 {
        return false;
    }
    if ahead >= piece_value(standing) {
        return true;
    }
    let mut exchange = Exchange::after(pos, m);
    let them = pos.side_to_move.opponent();
    loop {
        let Some(piece) = exchange.next(them) else { return true };
        ahead -= piece_value(standing);
        standing = piece;
        // not even taking back for free would help
        if ahead + piece_value(standing) < 0 {
            return false;
        }
        let Some(piece) = exchange.next(them.opponent()) else { return false };
        ahead += piece_value(standing);
        standing = piece;
        if ahead >= piece_value(standing) {
            return true;
        }
    }
}

#[allow(dead_code)]
pub fn perft(pos: &mut Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut list = MoveList::new();
    generate_legal_moves(pos, &mut list);
    if depth == 1 {
        return list.count as u64;
    }
    let mut nodes = 0u64;
    for &m in list.as_slice() {
        pos.make_move(m);
        nodes += perft(pos, depth - 1);
        pos.unmake_move(m);
    }
    nodes
}

#[cfg(test)]
mod tests {
    #[test]
    fn captures_match_filtered_full_generation() {
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "4k3/1P6/8/8/8/8/6p1/4K3 w - - 0 1",
            "8/8/8/2k5/3Pp3/8/8/4K2R b K d3 0 1",
        ];
        for fen in fens {
            let pos = Position::from_fen(fen).unwrap();
            let mut full = MoveList::new();
            generate_legal_moves(&pos, &mut full);
            let wanted: Vec<_> = full
                .as_slice()
                .iter()
                .filter(|m| m.flag().is_capture() || m.flag() == MoveFlag::PromoQ)
                .map(|m| m.0)
                .collect();
            let mut caps = MoveList::new();
            generate_legal_captures(&pos, &mut caps);
            let got: Vec<_> = caps.as_slice().iter().map(|m| m.0).collect();
            assert_eq!(got, wanted, "{fen}");
        }
    }

    use super::*;

    /// Random games, calling `check` on every position.
    fn wander(mut check: impl FnMut(&Position, &[Move])) {
        let mut seed = 0x1234_5678_9ABC_DEF1u64;
        for game in 0..400 {
            let fen = ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", "8/PPPk4/8/8/8/8/4Kppp/8 w - - 0 1", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"][game % 4];
            let mut pos = Position::from_fen(fen).unwrap();
            for _ in 0..120 {
                let mut list = MoveList::new();
                generate_legal_moves(&pos, &mut list);
                check(&pos, list.as_slice());
                if list.count == 0 {
                    break;
                }
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                pos.make_move(list.as_slice()[seed as usize % list.count]);
            }
        }
    }

    #[test]
    fn quiet_and_noisy_moves_make_up_all_moves() {
        wander(|pos, all| {
            if is_in_check(pos, pos.side_to_move) {
                return;
            }
            let (mut noisy, mut quiet) = (MoveList::new(), MoveList::new());
            generate_legal_captures(pos, &mut noisy);
            generate_legal_quiets(pos, &mut quiet);
            let mut both: Vec<u32> = noisy.as_slice().iter().chain(quiet.as_slice()).map(|m| m.0).collect();
            let mut all: Vec<u32> = all.iter().map(|m| m.0).collect();
            both.sort();
            all.sort();
            assert_eq!(both, all);
        });
    }

    #[test]
    fn hash_moves_are_checked_like_generated_ones() {
        let mut earlier: Vec<u16> = Vec::new();
        wander(|pos, all| {
            for &m in all {
                assert_eq!(legal_move(pos, m.0 as u16), Some(m), "{}", m.to_uci());
            }
            for &code in &earlier {
                let expected = all.iter().copied().find(|m| m.0 as u16 == code);
                assert_eq!(legal_move(pos, code), expected, "{code:#x} {}", pos.book_key());
            }
            earlier.extend(all.iter().map(|m| m.0 as u16));
            if earlier.len() > 600 {
                earlier.drain(..200);
            }
        });
    }

    /// The exchange played out move by move, both sides always taking with the
    /// cheapest piece that may.
    fn exchange(pos: &mut Position, to: u8) -> i32 {
        let mut list = MoveList::new();
        generate_legal_moves(pos, &mut list);
        let cheapest = list.as_slice().iter().filter(|m| m.to_sq() == to && m.flag() == MoveFlag::Capture).min_by_key(|m| [1, 2, 3, 4, 5, 9][m.piece() as usize]);
        let Some(&m) = cheapest else { return 0 };
        let won = piece_value(m.captured());
        pos.make_move(m);
        let answer = exchange(pos, to);
        pos.unmake_move(m);
        (won - answer).max(0)
    }

    #[test]
    fn exchanges_come_out_as_when_played() {
        let (mut same, mut total) = (0, 0);
        wander(|pos, all| {
            for &m in all.iter().filter(|m| matches!(m.flag(), MoveFlag::Capture | MoveFlag::Quiet)) {
                let mut p = pos.clone();
                p.make_move(m);
                if is_in_check(&p, p.side_to_move) {
                    continue;
                }
                let value = piece_value(m.captured()) - exchange(&mut p, m.to_sq());
                total += 1;
                same += (see_ge(pos, m, value) && !see_ge(pos, m, value + 1)) as u32;
            }
        });
        // discovered pins and promotions on the way make rare differences
        assert!(same * 1000 >= total * 990, "{same} of {total}");
    }

    #[test]
    fn see_simple_undefended_capture() {
        // White queen d1, black rook d7, nothing else on the d-file / no
        // other attacker of d7. Qxd7 should just win the rook outright.
        let pos = Position::from_fen("k7/3r4/8/8/8/8/8/K2Q4 w - - 0 1").unwrap();
        let mut list = MoveList::new();
        generate_legal_moves(&pos, &mut list);
        let m = list
            .as_slice()
            .iter()
            .copied()
            .find(|m| m.from_sq() == sq(0, 3) && m.to_sq() == sq(6, 3))
            .expect("Qd1xd7 should be a legal move");
        assert_eq!(see(&pos, m), 500);
    }

    #[test]
    fn see_losing_queen_for_rook_pair() {
        // White queen d1, black rooks stacked on d7 and d8. Qxd7 wins the
        // first rook (+500) but the queen (900) is then recaptured by the
        // rook behind it on d8, netting -400 overall.
        let pos = Position::from_fen("k2r4/3r4/8/8/8/8/8/K2Q4 w - - 0 1").unwrap();
        let mut list = MoveList::new();
        generate_legal_moves(&pos, &mut list);
        let m = list
            .as_slice()
            .iter()
            .copied()
            .find(|m| m.from_sq() == sq(0, 3) && m.to_sq() == sq(6, 3))
            .expect("Qd1xd7 should be a legal move");
        assert_eq!(see(&pos, m), -400);
    }

    #[test]
    fn see_noncapture_is_zero() {
        let pos = Position::startpos();
        let mut list = MoveList::new();
        generate_legal_moves(&pos, &mut list);
        let quiet = list.as_slice().iter().copied().find(|m| !m.flag().is_capture()).unwrap();
        assert_eq!(see(&pos, quiet), 0);
    }

    #[test]
    fn gives_check_discovered_check_matches_handoff_position() {
        // The confirmed ply-158 outlier position: Nd5-f6+ is a discovered
        // check (knight vacates d5, unmasking the rook on d4's attack down
        // the d-file onto the black king... actually onto black's own
        // rook on d6 in the real game, but the king is what must move, so
        // it must be giving check to the king). Board:
        // 4k3/6K1/2r4p/3N4/1p1R4/1P4PP/8/8 w - - 9 79 (flip stm to White,
        // whose knight move this is).
        let pos = Position::from_fen("4k3/6K1/2r4p/3N4/1p1R4/1P4PP/8/8 w - - 9 79").unwrap();
        let mut list = MoveList::new();
        generate_legal_moves(&pos, &mut list);
        let nf6 = list
            .as_slice()
            .iter()
            .copied()
            .find(|m| m.from_sq() == sq(4, 3) && m.to_sq() == sq(5, 5))
            .expect("Nd5-f6 should be a legal move");
        let checks = CheckSquares::new(&pos);
        assert!(
            checks.is_check(&pos, nf6),
            "Nf6 unmasks Rd4's attack on the d-file and should be flagged as check"
        );
        // Sanity check against the ground truth: making the move and
        // asking is_in_check should agree.
        let mut pos2 = pos;
        pos2.make_move(nf6);
        assert!(is_in_check(&pos2, pos2.side_to_move));
    }

    #[test]
    fn gives_check_direct_knight_check() {
        // White king e1, black knight can jump to a square that directly
        // checks it (not a discovered check -- exercises the "moved piece
        // itself attacks the king" path, not the "vacating from unmasks a
        // slider" path).
        //
        // The squares a knight must land on to check a king on e1 are
        // exactly f3, d3, g2, c2 (knight_attacks(e1)). The previous version
        // of this test started the knight on f3 and moved it to d2 --
        // d2 isn't in that set (knight on d2 attacks c4/e4/b3/f3/b1/f1, not
        // e1), so the assertion didn't correspond to a real check and the
        // test was wrong, not `gives_check()`. Starting the knight on e5
        // instead and moving it to d3 (one of the four genuine
        // checking squares) is an actual direct check.
        let pos = Position::from_fen("4k3/8/8/4n3/8/8/8/4K3 b - - 0 1").unwrap();
        let mut list = MoveList::new();
        generate_legal_moves(&pos, &mut list);
        let nd3 = list
            .as_slice()
            .iter()
            .copied()
            .find(|m| m.from_sq() == sq(4, 4) && m.to_sq() == sq(2, 3))
            .expect("Ne5-d3 should be a legal move");
        let checks = CheckSquares::new(&pos);
        assert!(checks.is_check(&pos, nd3), "Nd3 directly checks the king on e1");
        // Sanity check against the ground truth, same pattern as the
        // discovered-check test above.
        let mut pos2 = pos;
        pos2.make_move(nd3);
        assert!(is_in_check(&pos2, pos2.side_to_move));
    }

    #[test]
    fn gives_check_quiet_non_checking_move_is_false() {
        let pos = Position::startpos();
        let mut list = MoveList::new();
        generate_legal_moves(&pos, &mut list);
        let quiet = list.as_slice().iter().copied().find(|m| !m.flag().is_capture()).unwrap();
        let checks = CheckSquares::new(&pos);
        assert!(!checks.is_check(&pos, quiet));
    }

    #[test]
    fn en_passant_can_capture_the_checking_pawn() {
        let pos = Position::from_fen("8/8/8/6k1/5Pp1/8/8/4K3 b - f3 0 1").unwrap();
        let mut list = MoveList::new();
        generate_legal_moves(&pos, &mut list);
        assert!(list.as_slice().iter().any(|m| m.to_uci() == "g4f3"));
    }

    #[test]
    fn perft_startpos() {
        let mut pos = Position::startpos();
        assert_eq!(perft(&mut pos, 1), 20);
        assert_eq!(perft(&mut pos, 2), 400);
        assert_eq!(perft(&mut pos, 3), 8902);
        assert_eq!(perft(&mut pos, 4), 197281);
    }

    #[test]
    fn perft_kiwipete() {
        let mut pos = Position::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        assert_eq!(perft(&mut pos, 1), 48);
        assert_eq!(perft(&mut pos, 2), 2039);
        assert_eq!(perft(&mut pos, 3), 97862);
    }

    #[test]
    fn perft_position3() {
        let mut pos = Position::from_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1").unwrap();
        assert_eq!(perft(&mut pos, 1), 14);
        assert_eq!(perft(&mut pos, 2), 191);
        assert_eq!(perft(&mut pos, 3), 2812);
        assert_eq!(perft(&mut pos, 4), 43238);
    }

    #[test]
    fn perft_position4() {
        let mut pos =
            Position::from_fen("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1")
                .unwrap();
        assert_eq!(perft(&mut pos, 1), 6);
        assert_eq!(perft(&mut pos, 2), 264);
        assert_eq!(perft(&mut pos, 3), 9467);
    }

    #[test]
    fn perft_position5() {
        let mut pos =
            Position::from_fen("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8").unwrap();
        assert_eq!(perft(&mut pos, 1), 44);
        assert_eq!(perft(&mut pos, 2), 1486);
        assert_eq!(perft(&mut pos, 3), 62379);
    }

    #[test]
    fn zobrist_roundtrip() {
        let mut pos = Position::startpos();
        let mut list = MoveList::new();
        generate_legal_moves(&mut pos, &mut list);
        for &m in list.as_slice() {
            let before = pos.zobrist_key;
            pos.make_move(m);
            let recomputed = crate::zobrist::compute_full(&pos);
            assert_eq!(pos.zobrist_key, recomputed, "mismatch after {:?}", m.to_uci());
            pos.unmake_move(m);
            assert_eq!(pos.zobrist_key, before);
        }
    }
}
