#!/usr/bin/env python3
"""
morse_cipher.py — 摩斯密碼組合加密
加密流程：明文 → [第1層] Vigenère 位移(A-Z0-9) → [第1.5層] 恩尼格瑪轉子
          → [第2層] 摩斯編碼（每字元定長 6 碼對齊）→ [第3層] 點劃 XOR 翻轉（可輸出 點=0、長線=1）
解密流程：反向執行
"""
import hashlib
import sys

# ============================================================
# 區塊 1：字元集與摩斯對照表
# ============================================================
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"   # 36 個可用字元
N = len(ALPHABET)

MORSE = {
    'A': '.-',    'B': '-...',  'C': '-.-.',  'D': '-..',   'E': '.',
    'F': '..-.',  'G': '--.',   'H': '....',  'I': '..',    'J': '.---',
    'K': '-.-',   'L': '.-..',  'M': '--',    'N': '-.',    'O': '---',
    'P': '.--.',  'Q': '--.-',  'R': '.-.',   'S': '...',   'T': '-',
    'U': '..-',   'V': '...-',  'W': '.--',   'X': '-..-',  'Y': '-.--',
    'Z': '--..',
    '0': '-----', '1': '.----', '2': '..---', '3': '...--', '4': '....-',
    '5': '.....', '6': '-....', '7': '--...', '8': '---..', '9': '----.',
}
MORSE_REV = {v: k for k, v in MORSE.items()}

CHAR_SEP = ' '     # 字元之間
WORD_SEP = ' / '   # 單字之間


# ============================================================
# 區塊 2：金鑰串流產生器（由密碼衍生）
# ============================================================
def keystream(key: str, label: str):
    """以 SHA-256(key|label|counter) 產生無限位元組串流。
    label 讓不同層使用互相獨立的串流。"""
    counter = 0
    while True:
        block = hashlib.sha256(f"{key}|{label}|{counter}".encode()).digest()
        yield from block
        counter += 1


def bitstream(key: str, label: str):
    """把位元組串流拆成一個一個 bit。"""
    for byte in keystream(key, label):
        for i in range(8):
            yield (byte >> i) & 1


def randbelow(ks, n: int) -> int:
    """拒絕取樣：從位元組串流取得 0~n-1 的均勻亂數，消除 % 造成的偏差。"""
    limit = 256 - (256 % n)          # 只接受 < limit 的位元組
    while True:
        b = next(ks)
        if b < limit:
            return b % n


def shuffled(ks, items: list) -> list:
    """Fisher-Yates 洗牌，亂數來源為金鑰串流（同金鑰 → 同結果）。"""
    a = list(items)
    for i in range(len(a) - 1, 0, -1):
        j = randbelow(ks, i + 1)
        a[i], a[j] = a[j], a[i]
    return a


# ============================================================
# 區塊 3：第 1 層 — Vigenère 位移（mod 36）
# ============================================================
def vigenere(text: str, key: str, decrypt: bool = False) -> str:
    ks = keystream(key, "vigenere")
    out = []
    for ch in text:
        if ch == ' ':
            out.append(' ')          # 空白保留，作為單字分隔
            continue
        shift = randbelow(ks, N)
        idx = ALPHABET.index(ch)
        idx = (idx - shift) % N if decrypt else (idx + shift) % N
        out.append(ALPHABET[idx])
    return ''.join(out)


# ============================================================
# 區塊 3.5：第 1.5 層 — 恩尼格瑪轉子機（36 字元版）
# ============================================================
class Enigma:
    """結構：接線板 → 右轉子 → 中轉子 → 左轉子 → 反射器 → 左⁻¹ → 中⁻¹ → 右⁻¹ → 接線板
    所有接線、凹口(notch)、初始位置、環設定都由金鑰衍生。"""
    ROTORS = 3
    PLUG_PAIRS = 12

    def __init__(self, key: str):
        ks = keystream(key, "enigma")
        idx = list(range(N))
        # 轉子接線：每顆是 0~35 的一個排列，並建立反向表
        self.fwd = [shuffled(ks, idx) for _ in range(self.ROTORS)]
        self.inv = []
        for w in self.fwd:
            r = [0] * N
            for i, o in enumerate(w):
                r[o] = i
            self.inv.append(r)
        # 凹口：轉子轉到此位置時，會帶動左邊那顆
        self.notch = [randbelow(ks, N) for _ in range(self.ROTORS)]
        # 環設定(Ringstellung)：接線相對於字母環的偏移
        self.ring = [randbelow(ks, N) for _ in range(self.ROTORS)]
        # 初始位置(Grundstellung)
        self.pos = [randbelow(ks, N) for _ in range(self.ROTORS)]
        # 反射器：36 個字元兩兩配對，無不動點（對合排列）
        s = shuffled(ks, idx)
        self.refl = [0] * N
        for i in range(0, N, 2):
            a, b = s[i], s[i + 1]
            self.refl[a], self.refl[b] = b, a
        # 接線板：隨機 12 對互換，其餘不變
        s = shuffled(ks, idx)
        self.plug = list(range(N))
        for i in range(0, self.PLUG_PAIRS * 2, 2):
            a, b = s[i], s[i + 1]
            self.plug[a], self.plug[b] = b, a

    def step(self):
        """跳動邏輯（索引 0=左、1=中、2=右），每按一鍵、加密前先轉：
        1. 中轉子在凹口 → 中、左一起轉（雙步進 double-stepping 現象）
        2. 右轉子在凹口 → 帶動中轉子
        3. 右轉子每次都轉"""
        L, M, R = 0, 1, 2
        if self.pos[M] == self.notch[M]:
            self.pos[M] = (self.pos[M] + 1) % N
            self.pos[L] = (self.pos[L] + 1) % N
        elif self.pos[R] == self.notch[R]:
            self.pos[M] = (self.pos[M] + 1) % N
        self.pos[R] = (self.pos[R] + 1) % N

    def _through(self, c: int, r: int, table) -> int:
        """訊號經過第 r 顆轉子：先加上(位置-環設定)偏移，查表，再減回偏移。"""
        off = (self.pos[r] - self.ring[r]) % N
        return (table[r][(c + off) % N] - off) % N

    def press(self, c: int) -> int:
        self.step()
        c = self.plug[c]
        for r in (2, 1, 0):                  # 右 → 中 → 左
            c = self._through(c, r, self.fwd)
        c = self.refl[c]                     # 反射器折返
        for r in (0, 1, 2):                  # 左 → 中 → 右（反向接線）
            c = self._through(c, r, self.inv)
        return self.plug[c]


def enigma(text: str, key: str) -> str:
    """恩尼格瑪是自反的：同設定下加密 = 解密，所以只需一個函式。
    空白不按鍵、轉子不轉。"""
    m = Enigma(key)
    return ''.join(' ' if ch == ' ' else ALPHABET[m.press(ALPHABET.index(ch))]
                   for ch in text)


# ============================================================
# 區塊 4：第 2 層 — 摩斯編碼／解碼
# ============================================================
# 對齊寬度 = 最長摩斯碼(5) + 1 個起始標記 = 6
MAX_LEN = max(len(v) for v in MORSE.values())
WIDTH = MAX_LEN + 1


def pad(sym: str) -> str:
    """定長對齊：前頭補 '.'(0)，再接 '-'(1) 起始標記，最後是原摩斯碼。
    例：E '.'    → '....-.'  (000010)
        5 '.....'→ '-.....'  (100000)
    單純補零會讓 E/I/S/H/5 全變 00000，故需標記位元區分。"""
    return '.' * (MAX_LEN - len(sym)) + '-' + sym


def unpad(block: str) -> str:
    """去掉前導 '.'，再去掉第一個 '-'(起始標記)，剩下即原摩斯碼。"""
    if len(block) != WIDTH or '-' not in block:
        raise KeyError(block)
    return block[block.index('-') + 1:]


def to_morse(text: str, aligned: bool = True) -> str:
    f = pad if aligned else (lambda s: s)
    words = text.split(' ')
    return WORD_SEP.join(CHAR_SEP.join(f(MORSE[c]) for c in w) for w in words)


def from_morse(code: str, aligned: bool = True) -> str:
    f = unpad if aligned else (lambda s: s)
    words = code.split(WORD_SEP)
    return ' '.join(''.join(MORSE_REV[f(s)] for s in w.split(CHAR_SEP)) for w in words)


# ============================================================
# 區塊 5：第 3 層 — 點劃 XOR 翻轉
# ============================================================
def flip(code: str, key: str) -> str:
    """把 '.'=0、'-'=1，與金鑰 bit 做 XOR。
    分隔符號不動，所以長度結構保留；XOR 兩次即還原，加解密共用。"""
    bs = bitstream(key, "flip")
    out = []
    for c in code:
        if c in '.-':
            bit = (c == '-') ^ next(bs)
            out.append('-' if bit else '.')
        else:
            out.append(c)
    return ''.join(out)


# ============================================================
# 區塊 5.5：點劃 ⇄ 二進位（點=0，長線=1）
# ============================================================
def to_binary(code: str) -> str:
    return code.replace('.', '0').replace('-', '1')


def from_binary(code: str) -> str:
    return code.replace('0', '.').replace('1', '-')


# ============================================================
# 區塊 6：對外 API
# ============================================================
def normalize(text: str) -> str:
    text = ' '.join(text.upper().split())
    bad = {c for c in text if c != ' ' and c not in ALPHABET}
    if bad:
        raise ValueError(f"不支援的字元：{''.join(sorted(bad))}（只支援 A-Z、0-9、空白）")
    return text


def encrypt(plain: str, key: str, binary: bool = False) -> str:
    s = vigenere(normalize(plain), key)   # 第1層
    s = enigma(s, key)                    # 第1.5層
    s = to_morse(s)                       # 第2層
    s = flip(s, key)                      # 第3層
    return to_binary(s) if binary else s  # 可選：輸出 0/1


def decrypt(cipher: str, key: str) -> str:
    s = from_binary(cipher.strip())       # 自動接受 0/1 或 ./- 格式
    s = flip(s, key)                      # 反第3層
    s = from_morse(s)                     # 反第2層
    s = enigma(s, key)                    # 反第1.5層（自反）
    return vigenere(s, key, decrypt=True) # 反第1層


# ============================================================
# 區塊 7：命令列介面 / 自我測試
# ============================================================
def main():
    if len(sys.argv) == 4 and sys.argv[1] in ('enc', 'encb', 'dec'):
        mode, key, data = sys.argv[1:]
        if mode == 'dec':
            print(decrypt(data, key))
        else:
            print(encrypt(data, key, binary=(mode == 'encb')))
        return
    # 無參數：執行示範
    key, msg = "MySecret", "HELLO WORLD 2026"
    c = encrypt(msg, key)
    print("明文  :", msg)
    print("純摩斯:", to_morse(msg, aligned=False))
    print("對齊後:", to_binary(to_morse(msg)))
    print("密文  :", c)
    print("二進位:", encrypt(msg, key, binary=True))
    print("解二進位:", decrypt(encrypt(msg, key, binary=True), key))
    print("解密  :", decrypt(c, key))
    try:
        print("錯誤金鑰:", decrypt(c, "wrong"))
    except KeyError:
        print("錯誤金鑰: (無法解碼)")


if __name__ == '__main__':
    main()
