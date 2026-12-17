// MicroPython module around the Rust engine.
#include "py/dynruntime.h"

typedef struct {
    const char *fen;
    size_t fen_len;
    const char *played;
    size_t played_len;
    uint32_t nodes, ms, noise, seed, flags;
    void *arena;
    size_t arena_len;
    char *out;
    size_t out_len;
    int32_t result;
} request_t;

int wbm_best(request_t *r);
int wbm_moves(const char *fen, size_t len, char *out, size_t cap);
int wbm_play(const char *fen, size_t len, const char *uci, size_t uci_len, char *out, size_t cap);
int wbm_check(const char *fen, size_t len);

// not static: mpy_ld can't relocate static bss
char text[1400];

static mp_obj_t result(int n) {
    if (n == -2) {
        mp_raise_ValueError("arena too small");
    }
    if (n < 0) {
        mp_raise_ValueError("bad position or move");
    }
    return mp_obj_new_str(text, n);
}

// moves(fen) -> "e2e4 d2d4 ..."
static mp_obj_t moves(mp_obj_t fen_obj) {
    size_t len;
    const char *fen = mp_obj_str_get_data(fen_obj, &len);
    return result(wbm_moves(fen, len, text, sizeof(text)));
}
static MP_DEFINE_CONST_FUN_OBJ_1(moves_obj, moves);

// play(fen, move) -> fen
static mp_obj_t play(mp_obj_t fen_obj, mp_obj_t uci_obj) {
    size_t len, uci_len;
    const char *fen = mp_obj_str_get_data(fen_obj, &len);
    const char *uci = mp_obj_str_get_data(uci_obj, &uci_len);
    return result(wbm_play(fen, len, uci, uci_len, text, sizeof(text)));
}
static MP_DEFINE_CONST_FUN_OBJ_2(play_obj, play);

// check(fen) -> bool
static mp_obj_t check(mp_obj_t fen_obj) {
    size_t len;
    const char *fen = mp_obj_str_get_data(fen_obj, &len);
    int n = wbm_check(fen, len);
    if (n < 0) {
        result(n);
    }
    return mp_obj_new_bool(n);
}
static MP_DEFINE_CONST_FUN_OBJ_1(check_obj, check);

// best(fen, played, nodes, ms, noise, seed, arena[, flags]) -> move, "" if the game is over
// flags: 1 keep the table, 2 stop on a button press, 4 return "move score depth"
static mp_obj_t best(size_t n_args, const mp_obj_t *args) {
    request_t r;
    r.fen = mp_obj_str_get_data(args[0], &r.fen_len);
    r.played = mp_obj_str_get_data(args[1], &r.played_len);
    r.nodes = mp_obj_get_int(args[2]);
    r.ms = mp_obj_get_int(args[3]);
    r.noise = mp_obj_get_int(args[4]);
    r.seed = mp_obj_get_int(args[5]);
    mp_buffer_info_t arena;
    mp_get_buffer_raise(args[6], &arena, MP_BUFFER_RW);
    r.arena = arena.buf;
    r.arena_len = arena.len;
    r.flags = n_args > 7 ? mp_obj_get_int(args[7]) : 0;
    r.out = text;
    r.out_len = sizeof(text);
    return result(wbm_best(&r));
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(best_obj, 7, 8, best);

mp_obj_t mpy_init(mp_obj_fun_bc_t *self, size_t n_args, size_t n_kw, mp_obj_t *args) {
    MP_DYNRUNTIME_INIT_ENTRY

    mp_store_global(MP_QSTR_moves, MP_OBJ_FROM_PTR(&moves_obj));
    mp_store_global(MP_QSTR_play, MP_OBJ_FROM_PTR(&play_obj));
    mp_store_global(MP_QSTR_check, MP_OBJ_FROM_PTR(&check_obj));
    mp_store_global(MP_QSTR_best, MP_OBJ_FROM_PTR(&best_obj));

    MP_DYNRUNTIME_INIT_EXIT
}
