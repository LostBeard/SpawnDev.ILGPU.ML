"""Small vocabularies of the two tokenizers that only models for vectors have, as a GGUF file holds them, and what the original libraries make of some texts.

  python make_embedding_tokenizers.py --out <embedding-tokenizers.json>

Word pieces (BERT) by Hugging Face's tokenizers, unigrams with a table of character replacements (XLM-RoBERTa) by sentencepiece. Both are trained here on the sentences below, so nothing of a published model is in the file.
"""
import argparse, base64, io, json, os, tempfile, unicodedata
import sentencepiece as spm, tokenizers
from sentencepiece import sentencepiece_model_pb2 as pb
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers

CORPUS = """The harbour lights were burning when the last boat came in, and nobody on the pier said a word.
She keeps the seeds in paper bags, sorted by month, and writes the year on every one of them.
A steam engine turns heat into motion; the first ones pumped water out of the mines.
How do I sort a list of numbers in the right order? You compare two of them and exchange them when they stand wrong.
Die alte Mühle am Fluss mahlt seit Jahren kein Korn mehr, aber das Rad dreht sich noch.
Größere Städte haben längere Straßen, und die Leute gehen schneller.
Le café du coin ouvre à six heures, même en été, et ferme très tard.
El niño corre por la montaña mañana por la mañana.
今天的天气很好，我们去公园散步。 図書館で本を読みます。 東京は大きい町です。
Prices rose by 3.5% in 2024, from $5.00 to $5.18 (see page 12).
Кошка сидит на окне и смотрит на улицу. Η θάλασσα είναι ήρεμη σήμερα.
Search engines compare the vector of a question with the vectors of all documents and show the nearest ones first.""".split('\n')

TEXTS = ["The lights were burning.", "the harbour, the pier; the boat!", "  two  spaces   and a tab\there \n and a new line ", "", " ", "Größere Städte haben längere Straßen", "CAFÉ à six heures", "El niño corre mañana",
         "e\u0301te\u0301 and u\u0308ber", "今天的天气很好,我们去公园", "図書館で本を読みます。", "Prices: $5.00 (3.5%) & more, C# or C++?", "don't can't it's", "unbelievableness of characterization", "Кошка сидит на окне", "Η ΘΆΛΑΣΣΑ είναι ΉΡΕΜΗ ΣΉΜΕΡΑΣ",
         "ＦＵＬＬ ｗｉｄｔｈ １２３", "ﬁne oﬃce ﬂow ﬆ", "x\u00a0y\u2003z\u3000w", "zero\u200bwidth\u200djoin\ufeffmark", "control\u0001char\u0007s\u0085x", "emoji 🙂 and 👩‍👩‍👧 here", "a\u00adb soft", "½ of ² and ℃ ™", "हिन्दी में लिखा", "안녕하세요 세계", "İstanbul Iğdır ıslak", "…dots… “quotes” ‘single’ – dash — long",
         "https://example.org/a_b?c=d&e=1", "x" * 101, "y" * 100, "\ufffd bad \U0001F1E9\U0001F1EA", "▁mark ▁ alone", "ǅ ǆ ẞ ŉ", "A" + "\u0300" * 5 + "b", "1234567890", "\u2028line\u2029par"]


def word_pieces(lower, size):
    """BERT's tokenizer: its rules of cutting words, and words into the longest pieces known."""
    t = Tokenizer(models.WordPiece(unk_token='[UNK]', max_input_chars_per_word=100)); t.normalizer = normalizers.BertNormalizer(clean_text=True, handle_chinese_chars=True, strip_accents=None, lowercase=lower); t.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    t.train_from_iterator(CORPUS * 3, trainers.WordPieceTrainer(vocab_size=size, min_frequency=1, special_tokens=['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]'], continuing_subword_prefix='##', show_progress=False))
    vocab = sorted(t.get_vocab().items(), key=lambda v: v[1]); pieces = [p if i < 5 else p[2:] if p.startswith('##') else '\u2581' + p for i, (p, _) in enumerate(vocab)]          # as convert_hf_to_gguf.py writes them
    return {'keys': {'tokenizer.ggml.model': 'bert', 'tokenizer.ggml.pre': 'default', **({} if lower else {'tokenizer.ggml.normalizer.lowercase': False, 'tokenizer.ggml.normalizer.strip_accents': False}),
                     'tokenizer.ggml.unknown_token_id': 1, 'tokenizer.ggml.bos_token_id': 2, 'tokenizer.ggml.seperator_token_id': 3, 'tokenizer.ggml.padding_token_id': 0, 'tokenizer.ggml.mask_token_id': 4},
            'tokens': pieces, 'types': [3 if i in (0, 2, 3, 4) else 2 if i == 1 else 1 for i in range(len(pieces))], 'texts': [[x, t.encode(x, add_special_tokens=False).ids] for x in TEXTS]}


def unigrams(size, rules, bytes_too, own, squeeze=True, front=True):
    """sentencepiece's unigram model with a table of character replacements of its own rules."""
    out = io.BytesIO(); folder = tempfile.mkdtemp(); table = os.path.join(folder, 'rules.tsv')
    with open(table, 'w', encoding='utf-8', newline='\n') as f:
        for a, b in rules: f.write(' '.join(f'{ord(c):04X}' for c in a) + '\t' + ' '.join(f'{ord(c):04X}' for c in b) + '\n')
    spm.SentencePieceTrainer.train(sentence_iterator=iter(CORPUS * 3), model_writer=out, vocab_size=size, model_type='unigram', bos_id=0, pad_id=1, eos_id=2, unk_id=3, normalization_rule_tsv=table, byte_fallback=bytes_too, user_defined_symbols=own,
                                   character_coverage=.98, hard_vocab_limit=False, remove_extra_whitespaces=squeeze, add_dummy_prefix=front, num_threads=1, minloglevel=2)
    p = spm.SentencePieceProcessor(model_proto=out.getvalue()); m = pb.ModelProto(); m.ParseFromString(out.getvalue()); kinds = {'NORMAL': 1, 'UNKNOWN': 2, 'CONTROL': 3, 'USER_DEFINED': 4, 'UNUSED': 5, 'BYTE': 6}
    return {'keys': {'tokenizer.ggml.model': 't5', 'tokenizer.ggml.pre': 'default', 'tokenizer.ggml.add_space_prefix': front, 'tokenizer.ggml.remove_extra_whitespaces': squeeze, 'tokenizer.ggml.add_bos_token': True, 'tokenizer.ggml.add_eos_token': True,
                     'tokenizer.ggml.unknown_token_id': 3, 'tokenizer.ggml.bos_token_id': 0, 'tokenizer.ggml.eos_token_id': 2, 'tokenizer.ggml.padding_token_id': 1},
            'charsmap': base64.b64encode(m.normalizer_spec.precompiled_charsmap).decode(), 'tokens': [x.piece for x in m.pieces], 'scores': [round(x.score, 6) for x in m.pieces], 'types': [kinds[pb.ModelProto.SentencePiece.Type.Name(x.type)] for x in m.pieces],
            'texts': [[x, p.encode(x)] for x in TEXTS + [w + ' ' + x for w in own for x in ('and ' + w + ' again', w + w + 'x')]]}


def rules():
    """What NFKC and the white space rules of the published models do, for the characters of the texts."""
    r = {}
    for c in sorted({c for t in TEXTS + CORPUS for c in t} | {chr(c) for c in range(0xFF01, 0xFF5F)}):
        n = unicodedata.normalize('NFKC', c)
        if unicodedata.category(c) in ('Zs', 'Zl', 'Zp') and c != ' ' or c in '\t\n\r\u0085': r[c] = ' '
        elif unicodedata.category(c) == 'Cc' or c in '\u200b\ufeff\u00ad': r[c] = ''
        elif n != c and ' ' not in n: r[c] = n
    for base in 'aeouAn':
        for mark in '\u0301\u0308\u0300\u0303':
            if len(n := unicodedata.normalize('NFC', base + mark)) == 1: r[base + mark] = n        # two characters for one
    return sorted(r.items())


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--out', required=True); a = a.parse_args(); table = rules()
    made = {'made_by': f'tools/gguf-kinds/make_embedding_tokenizers.py, tokenizers {tokenizers.__version__}, sentencepiece {spm.__version__}',
            'cases': [{'name': 'word pieces', **word_pieces(True, 420)}, {'name': 'word pieces that keep capitals and accents', **word_pieces(False, 420)}, {'name': 'unigrams', **unigrams(330, table, False, [])},
                      {'name': 'unigrams, bytes, pieces of its own, spaces kept', **unigrams(600, table, True, ['<mask>', 'ﬁne', '<mask>s'], squeeze=False, front=False)}]}
    json.dump(made, open(a.out, 'w', encoding='utf-8', newline='\n'), ensure_ascii=True, separators=(',', ':'))
    for c in made['cases']: print(c['name'], len(c['tokens']), 'pieces,', len(c['texts']), 'texts,', sum(len(t[1]) for t in c['texts']), 'tokens,', len(c.get('charsmap', '')), 'characters of the table'); print('  ', [(t[0][:20], [c['tokens'][i] for i in t[1]][:9]) for t in c['texts'][5:28:3]])
    print(os.path.getsize(a.out), 'bytes')
