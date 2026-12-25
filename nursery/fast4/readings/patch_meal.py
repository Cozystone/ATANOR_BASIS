# 12-25 09:34, the food room, not the brain: a bite takes a second to eat (bit 33554432 for the look that decides).  Until now it was swallowed in no time, yet felt for as long as the look lasted: at four looks a second a quarter of a second of taste, at one look in two seconds two.
# Now: for one second the hand stays at the food and the belly fills evenly; what the infant chooses in that second is not carried out; the food begins to grow again when the second is over.  At one look a second nothing changes: it is the old room, number for number.
from pathlib import Path
def patch(f, L):
    p = Path('fast4') / f; s = p.read_text(encoding='utf-8')
    for a, b in L: assert s.count(a) == 1, (f, s.count(a), a[:140]); s = s.replace(a, b)
    return p, s
D_ = [patch('life.cu', [
 ("OPEN = 8388608 };", "OPEN = 8388608, CHEW = 33554432 };      // CHEW is no gift but a rule of the food room: a bite takes a second to eat\n               "),
 ("float sway, now, clock, ate;", "float sway, now, clock, ate, meal, mealw; bool chew, busy;"),
 ("    kind = kind_; hid = hid_; harm = harm_; floor_ = fl;", "    meal = mealw = 0; busy = false; kind = kind_; hid = hid_; harm = harm_; floor_ = fl;"),
 ("    e = wire[a]; float dv = (e < K ? v[e] : 0.f) * dt;", "    busy = meal > 0; e = busy ? food : wire[a]; float dv = busy ? 0.f : (e < K ? v[e] : 0.f) * dt;"),
 ("      if (eaten) { dv = .4f * fmaxf(1.f - .2f * (clock - m), 0.f); lump = true; clock = 0.f; bad = false; } else {", "      if (chew && (eaten || busy)) { if (eaten) { meal = 1.f; mealw = .4f * fmaxf(1.f - .2f * (clock - m), 0.f); clock = 0.f; bad = false; } float d1 = fminf(dt, meal); dv = mealw * d1; meal = meal - d1 > EP ? meal - d1 : 0.f; clock += dt - d1; }      // the food grows again once the meal is over\n      else if (eaten) { dv = .4f * fmaxf(1.f - .2f * (clock - m), 0.f); lump = true; clock = 0.f; bad = false; } else {"),
 ("if (!hid && form3 && e < K) {", "if (!hid && form3 && e < K && !busy) {"),
 ("(e == food_ ? 1.f : 0.f)", "(e == food_ && !wd.busy ? 1.f : 0.f)"),
 ("marks[rec] = al | rt << 1 | pr << 2 | tried << 4;", "marks[rec] = al | rt << 1 | pr << 2 | tried << 4; if (wd.busy) for (int q = 0; q < A; q++) if (wd.wire[q] == e) a = q;      // what is felt is the hand that is eating, whatever was chosen meanwhile\n   "),
])]
for p, s in D_: p.write_text(s, encoding='utf-8', newline='\n'); print(p, 'patched')
