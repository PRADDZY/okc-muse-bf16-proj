import Std

set_option autoImplicit false

namespace DecodeModel

/-- The offset code uses three bits for exponent offset and one for sign. -/
def encodeHighByte (high base : Nat) : Nat :=
  high / 128 * 8 + (high % 128 - base)

/-- Rebuild a high byte from sign, window base, and three-bit exponent offset. -/
def decodeHighByte (base code : Nat) : Nat :=
  code / 8 * 128 + base + code % 8

/-- Split a BF16 bit pattern into the raw low byte and four-bit high-byte code. -/
def encodeBF16_12 (bits base : Nat) : Prod Nat Nat :=
  (encodeHighByte (bits / 256) base, bits % 256)

/-- Decode the four-bit code and the unchanged eight low bits. -/
def decodeBF16_12 (base : Nat) (packed : Prod Nat Nat) : Nat :=
  decodeHighByte base packed.1 * 256 + packed.2

/-- A BF16 12-bit decode reconstructs its 16-bit input inside an 8-value exponent window. -/
theorem decodeBF16_12_exact
    (bits base : Nat)
    (_hbits : bits < 65536)
    (_hbase : base + 8 <= 128)
    (hlo : base <= (bits / 256) % 128)
    (hhi : (bits / 256) % 128 < base + 8) :
    decodeBF16_12 base (encodeBF16_12 bits base) = bits := by
  unfold decodeBF16_12 encodeBF16_12 decodeHighByte encodeHighByte
  omega

/-- The encoded high-byte code and low byte fit in four and eight bits. -/
theorem encodeBF16_12_fits
    (bits base : Nat)
    (_hbits : bits < 65536)
    (_hbase : base + 8 <= 128)
    (hlo : base <= (bits / 256) % 128)
    (hhi : (bits / 256) % 128 < base + 8) :
    And ((encodeBF16_12 bits base).1 < 16) ((encodeBF16_12 bits base).2 < 256) := by
  unfold encodeBF16_12 encodeHighByte
  have hhigh : bits / 256 < 256 := by omega
  have hsign : bits / 256 / 128 < 2 := by omega
  have hoff : bits / 256 % 128 - base < 8 := by omega
  constructor <;> omega
/-- A row-local 32-bit bitmap, with one bit per uint32 BF16 pair. -/
abbrev PairMask := Fin 32 -> Bool

/-- The low `i` bits: the finite-bit interpretation of `(1 << i) - 1`. -/
def lowMask (i : Nat) : PairMask := fun bit => decide (bit.val < i)

/-- Pointwise bitmap AND. -/
def bitmapAnd (left right : PairMask) : PairMask := fun bit => left bit && right bit

/-- Read a row-local bitmap slot. -/
def maskBit (mask : PairMask) (i : Nat) : Bool :=
  if h : i < 32 then mask (Fin.mk i h) else false

/-- Set-bit positions below a width, in increasing order. -/
def setSlotsBefore (mask : PairMask) : Nat -> List Nat
  | 0 => []
  | n + 1 => if maskBit mask n then setSlotsBefore mask n ++ [n] else setSlotsBefore mask n

/-- Population count of the first `width` bits of a finite bitmap. -/
def popcount (mask : PairMask) (width : Nat) : Nat :=
  (setSlotsBefore mask width).length

/-- Rank is `popcount(mask & ((1 << i) - 1))`, with bitmap operations interpreted bitwise. -/
def pairRank (mask : PairMask) (i : Nat) : Nat :=
  popcount (bitmapAnd mask (lowMask i)) i

theorem setSlotsBefore_congr (left right : PairMask) (width : Nat)
    (heq : forall bit, bit < width -> maskBit left bit = maskBit right bit) :
    setSlotsBefore left width = setSlotsBefore right width := by
  induction width with
  | zero => rfl
  | succ width ih =>
      have hprev : forall bit, bit < width -> maskBit left bit = maskBit right bit := by
        intro bit hbit
        exact heq bit (by omega)
      have hlast := heq width (by omega)
      simp only [setSlotsBefore]
      rw [ih hprev]
      rw [hlast]

theorem setSlotsBefore_lowMask (mask : PairMask) (i : Nat) (hi : i <= 32) :
    setSlotsBefore (bitmapAnd mask (lowMask i)) i = setSlotsBefore mask i := by
  apply setSlotsBefore_congr
  intro bit hbit
  have hlt : bit < 32 := by omega
  simp [maskBit, bitmapAnd, lowMask, hlt, hbit]
theorem pairRank_eq_prefix_length (mask : PairMask) (i : Nat) (hi : i <= 32) :
    pairRank mask i = (setSlotsBefore mask i).length := by
  unfold pairRank popcount
  rw [setSlotsBefore_lowMask mask i hi]
/-- Set-bit positions in an interval, in increasing order. -/
def setSlotsFrom (mask : PairMask) (start : Nat) : Nat -> List Nat
  | 0 => []
  | n + 1 =>
      if maskBit mask (start + n) then setSlotsFrom mask start n ++ [start + n]
      else setSlotsFrom mask start n

theorem setSlotsBefore_add (mask : PairMask) (start count : Nat) :
    setSlotsBefore mask (start + count) =
      setSlotsBefore mask start ++ setSlotsFrom mask start count := by
  induction count with
  | zero => simp [setSlotsFrom]
  | succ count ih =>
      change
        (if maskBit mask (start + count) = true then
            setSlotsBefore mask (start + count) ++ [start + count]
          else setSlotsBefore mask (start + count)) =
        setSlotsBefore mask start ++
          (if maskBit mask (start + count) = true then
              setSlotsFrom mask start count ++ [start + count]
            else setSlotsFrom mask start count)
      by_cases hbit : maskBit mask (start + count) = true
      case pos =>
        simp only [if_pos hbit]
        rw [ih]
        simp [List.append_assoc]
      case neg =>
        simp only [if_neg hbit]
        rw [ih]

/-- A row-local compact sorted table stores escaped slots and original uint32 pairs. -/
def compactPairs (mask : PairMask) (original : Nat -> UInt32) : List (Prod Nat UInt32) :=
  (setSlotsBefore mask 32).map (fun slot => (slot, original slot))

theorem get?_before_snoc {alpha : Type} (before suffix : List alpha) (entry : alpha) :
    (before ++ entry :: suffix)[before.length]? = some entry := by
  induction before with
  | nil => rfl
  | cons _ before ih => simp

/-- The row-local bitmap rank selects the exact escaped slot in the compact table. -/
theorem compactPair_at_rank
    (mask : PairMask) (original : Nat -> UInt32) (i : Nat)
    (hi : i < 32) (hset : maskBit mask i = true) :
    (compactPairs mask original)[pairRank mask i]? = some (i, original i) := by
  let before := (setSlotsBefore mask i).map (fun slot => (slot, original slot))
  let suffix :=
    (setSlotsFrom mask (i + 1) (32 - (i + 1))).map
      (fun slot => (slot, original slot))
  have hsplit :
      setSlotsBefore mask 32 = setSlotsBefore mask i ++ [i] ++
        setSlotsFrom mask (i + 1) (32 - (i + 1)) := by
    have hdecomp : (i + 1) + (32 - (i + 1)) = 32 := by omega
    calc
      setSlotsBefore mask 32 = setSlotsBefore mask ((i + 1) + (32 - (i + 1))) := by
        rw [hdecomp]
      _ = setSlotsBefore mask (i + 1) ++ setSlotsFrom mask (i + 1) (32 - (i + 1)) :=
        setSlotsBefore_add mask (i + 1) (32 - (i + 1))
      _ = setSlotsBefore mask i ++ [i] ++ setSlotsFrom mask (i + 1) (32 - (i + 1)) := by
        simp [setSlotsBefore, hset, List.append_assoc]
  have htable : compactPairs mask original = before ++ (i, original i) :: suffix := by
    simp [compactPairs, before, suffix, hsplit, List.map_append]
  have hrank : pairRank mask i = before.length := by
    simpa [before] using pairRank_eq_prefix_length mask i (Nat.le_of_lt hi)
  rw [htable, hrank]
  exact get?_before_snoc before suffix (i, original i)

/-- Replace a decoded pair from a compact table when its slot matches. -/
def replacePair (table : List (Prod Nat UInt32)) (slot rank : Nat) (decoded : UInt32) : UInt32 :=
  match table[rank]? with
  | some (entrySlot, original) => if entrySlot = slot then original else decoded
  | none => decoded

/-- Replacing an escaped pair restores the exact original 32-bit pair. -/
theorem replaceEscapedPair_exact
    (mask : PairMask) (original decoded : Nat -> UInt32) (i : Nat)
    (hi : i < 32) (hset : maskBit mask i = true) :
    replacePair (compactPairs mask original) i (pairRank mask i) (decoded i) = original i := by
  unfold replacePair
  rw [compactPair_at_rank mask original i hi hset]
  simp

/-- Three-bit XOR as a finite value, matching the CUDA swizzle's XOR. -/
def xor3 (a b : Fin 8) : Fin 8 :=
  Fin.mk (Nat.xor a.val b.val) (Nat.xor_lt_two_pow (n := 3) a.isLt b.isLt)
theorem xor3_untruncated (a b : Fin 8) :
    (xor3 a b).val = Nat.xor a.val b.val := by
  rfl

theorem xor3_cancel_left (key a : Fin 8) :
    xor3 key (xor3 key a) = a := by
  apply Fin.ext
  change Nat.xor key.val (Nat.xor key.val a.val) = a.val
  have hassoc : Nat.xor key.val (Nat.xor key.val a.val) =
      Nat.xor (Nat.xor key.val key.val) a.val := by
    simpa using (Nat.xor_assoc key.val key.val a.val).symm
  rw [hassoc]
  simp
/-- CUDA's physical uint32 pair slot for row `r` and BF16 pair `p`. -/
def pairSwizzle (r : Fin 64) (p : Fin 32) : Nat :=
  r.val * 32 +
    (xor3 (Fin.mk (r.val % 8) (Nat.mod_lt _ (by omega)))
      (Fin.mk (p.val / 4) (by have hp := p.isLt; omega))).val * 4 + p.val % 4

/-- Every logical BF16 pair maps to an in-bounds uint32 slot. -/
theorem pairSwizzle_lt_2048 (r : Fin 64) (p : Fin 32) :
    pairSwizzle r p < 2048 := by
  have hr : r.val < 64 := r.isLt
  have hp : p.val < 32 := p.isLt
  unfold pairSwizzle
  have hx : (xor3 (Fin.mk (r.val % 8) (Nat.mod_lt _ (by omega)))
      (Fin.mk (p.val / 4) (by have hp' := p.isLt; omega))).val < 8 :=
    (xor3 (Fin.mk (r.val % 8) (Nat.mod_lt _ (by omega)))
      (Fin.mk (p.val / 4) (by have hp' := p.isLt; omega))).isLt
  have hlow : p.val % 4 < 4 := Nat.mod_lt _ (by omega)
  omega
/-- The 64-row, 32-pair swizzle is injective over its logical coordinate domain. -/
theorem pairSwizzle_injective
    (r1 r2 : Fin 64) (p1 p2 : Fin 32)
    (heq : pairSwizzle r1 p1 = pairSwizzle r2 p2) :
    And (r1 = r2) (p1 = p2) := by
  have hr1 : r1.val < 64 := r1.isLt
  have hr2 : r2.val < 64 := r2.isLt
  have hp1 : p1.val < 32 := p1.isLt
  have hp2 : p2.val < 32 := p2.isLt
  have hx1 : (xor3 (Fin.mk (r1.val % 8) (Nat.mod_lt _ (by omega)))
      (Fin.mk (p1.val / 4) (by have hp := p1.isLt; omega))).val < 8 :=
    (xor3 (Fin.mk (r1.val % 8) (Nat.mod_lt _ (by omega)))
      (Fin.mk (p1.val / 4) (by have hp := p1.isLt; omega))).isLt
  have hx2 : (xor3 (Fin.mk (r2.val % 8) (Nat.mod_lt _ (by omega)))
      (Fin.mk (p2.val / 4) (by have hp := p2.isLt; omega))).val < 8 :=
    (xor3 (Fin.mk (r2.val % 8) (Nat.mod_lt _ (by omega)))
      (Fin.mk (p2.val / 4) (by have hp := p2.isLt; omega))).isLt
  have hlow1 : p1.val % 4 < 4 := Nat.mod_lt _ (by omega)
  have hlow2 : p2.val % 4 < 4 := Nat.mod_lt _ (by omega)
  have hrow : r1.val = r2.val := by
    unfold pairSwizzle at heq
    omega
  have hlocal :
      (xor3 (Fin.mk (r1.val % 8) (Nat.mod_lt _ (by omega)))
        (Fin.mk (p1.val / 4) (by have hp := p1.isLt; omega))).val * 4 + p1.val % 4 =
      (xor3 (Fin.mk (r2.val % 8) (Nat.mod_lt _ (by omega)))
        (Fin.mk (p2.val / 4) (by have hp := p2.isLt; omega))).val * 4 + p2.val % 4 := by
    unfold pairSwizzle at heq
    omega
  have hquot :
      (xor3 (Fin.mk (r1.val % 8) (Nat.mod_lt _ (by omega)))
        (Fin.mk (p1.val / 4) (by have hp := p1.isLt; omega))).val =
      (xor3 (Fin.mk (r2.val % 8) (Nat.mod_lt _ (by omega)))
        (Fin.mk (p2.val / 4) (by have hp := p2.isLt; omega))).val := by
    omega
  have hrem : p1.val % 4 = p2.val % 4 := by omega
  have hgroup : p1.val / 4 = p2.val / 4 := by
    let key : Fin 8 := Fin.mk (r1.val % 8) (Nat.mod_lt _ (by omega))
    have hquot' := hquot
    rw [hrow.symm] at hquot'
    have hfin :
        xor3 key (Fin.mk (p1.val / 4) (by have hp := p1.isLt; omega)) =
        xor3 key (Fin.mk (p2.val / 4) (by have hp := p2.isLt; omega)) := by
      apply Fin.ext
      simpa [key] using hquot'
    have hcancel := congrArg (fun x => xor3 key x) hfin
    have hvalues := congrArg Fin.val hcancel
    simpa [key, xor3_cancel_left] using hvalues
  have hrowFin : r1 = r2 := Fin.ext hrow
  have hpFin : p1 = p2 := Fin.ext (by omega)

  exact And.intro hrowFin hpFin

end DecodeModel