# Why does calling to mind fall from the second table on (true looks, always right: .52 .45 .43 .41), when the pull stays (.53 .52 .52 .50)?  A guess of 08:44: at every table the three things get their names anew out of seventeen words, so the same word has named another thing at an earlier table.  The pull asks 'which name belongs to this look' (new looks, nothing old in the way); calling to mind asks 'which look belongs to this name' and gets the old ones mixed in.  At home names stay.  Test: no word is ever used twice.
JUST_LOAD = True
import torch; torch.set_num_threads(3)
exec(compile(open('WORK/maker/bench/draft/b26_play.py', encoding='utf-8').read().replace('lib_trust', 'lib_image'), 'b26', 'exec'), globals()); go = go_; R1, K_ = ('learn', 16., 1.2, .1, .25), dict(own=True, keep='unheard')
Lk, X_ = np.load(HD_ + 'looks29_by_eye.npz'), np.load(HD_ + 'diary_pieces_body_g5_29.npz'); Play.TAB = tables(Lk['tables, same = same thread'].astype(np.float32), X_['near'], X_['nb'])
class Once(Play):
    def start(s): super().start(); v = type(s).__mro__[1].visit; W_ = s.word.shape[1]; q_ = torch.rand(s.n, 17, generator=torch.Generator().manual_seed(77)).argsort(1); s.word = q_[:, 3 * v:3 * v + 3]
ROOM = Once; kw = dict(true_=1., chat_=.2); print('--- TRUE LOOKS, always right, no word used twice')
say('PULL 16 x trust', go(R1, image=('no', 0., 16.), **K_, **kw)); say('CALL TO MIND, mended, trust, where its name fits best', go(R1, image=('ownk', 1., 0.), **K_, **kw)); say('CALL TO MIND, mended, trust, where its look is seen', go(R1, image=('own', 1., 0.), **K_, **kw))
