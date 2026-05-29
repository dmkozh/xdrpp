// -*- C++ -*-

/** \file shared_bytes.h
 *
 * A byte container that is API-compatible with the read/write parts of
 * \c std::vector<std::uint8_t> used by xdrpp's \c opaque_vec, with two
 * representations chosen by size:
 *
 *   - **Inline (\c kInlineCapacity bytes or fewer)**: the bytes live
 *     directly inside the \c shared_bytes object. No heap allocation,
 *     no shared-pointer overhead, and clones are plain memcpy. This
 *     matches the cost profile of small fixed-size fields (e.g. ed25519
 *     keys, hashes) and avoids pinning a shared buffer alive for a
 *     handful of bytes.
 *
 *   - **Shared (larger than \c kInlineCapacity)**: a refcounted
 *     \c std::shared_ptr<uint8_t[]> backs the bytes. Clones bump the
 *     refcount in O(1) and mutations are copy-on-write. The decoder's
 *     \c share() entry point lets us emit a view into an external wire
 *     buffer without copying.
 *
 * The threshold is fixed (\c kInlineCapacity = 32) so most common XDR
 * opaque<> fields — hashes, signatures up to 32 bytes, short symbols,
 * small SCBytes — fit inline.
 *
 * Mutation is supported via the same set of methods that \c std::vector
 * provides (\c resize, \c push_back, \c assign, mutable \c data() /
 * \c operator[], etc.). Growing past the inline threshold transitions
 * the storage to the shared representation; a mutation on a shared
 * (use_count > 1) buffer triggers copy-on-write.
 */

#ifndef _XDRPP_SHARED_BYTES_H_HEADER_INCLUDED_
#define _XDRPP_SHARED_BYTES_H_HEADER_INCLUDED_ 1

#include <algorithm>
#include <cassert>
#include <compare>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace xdr {

template<typename T> struct xdr_traits;

namespace detail {

//! Round up to a power-of-two capacity used for amortized growth.
inline std::size_t
shared_bytes_round_capacity(std::size_t n)
{
  std::size_t cap = 16;
  while (cap < n)
    cap <<= 1;
  return cap;
}

//! Allocate a uniquely-owned shared_ptr to an uninitialized byte buffer.
inline std::shared_ptr<std::uint8_t[]>
shared_bytes_alloc(std::size_t n)
{
  return std::shared_ptr<std::uint8_t[]>(new std::uint8_t[n]);
}

} // namespace detail

//! A small-buffer-optimized, copy-on-write byte container used as the
//! storage type for \c opaque_vec.
//!
//! Inline state (\c size() <= \c kInlineCapacity) keeps bytes in the
//! object; shared state (\c size() > \c kInlineCapacity) keeps them in a
//! refcounted heap buffer that can be aliased by other instances.
template<std::uint32_t MAX = 0xfffffffcu>
class shared_bytes {
public:
  using value_type = std::uint8_t;
  using size_type = std::size_t;
  using difference_type = std::ptrdiff_t;
  using reference = std::uint8_t &;
  using const_reference = const std::uint8_t &;
  using pointer = std::uint8_t *;
  using const_pointer = const std::uint8_t *;
  using iterator = std::uint8_t *;
  using const_iterator = const std::uint8_t *;
  using reverse_iterator = std::reverse_iterator<iterator>;
  using const_reverse_iterator = std::reverse_iterator<const_iterator>;

  //! Bytes <= this threshold are stored inline (no heap allocation).
  static constexpr size_type kInlineCapacity = 32;

  static constexpr std::uint32_t max_size() noexcept { return MAX; }

  static void check_size(size_type n)
  {
    if (n > max_size())
      throw std::length_error("shared_bytes overflow");
  }

  shared_bytes() noexcept { construct_inline_empty(); }

  shared_bytes(const shared_bytes &other)
  {
    construct_inline_empty();
    copy_from(other);
  }

  shared_bytes(shared_bytes &&other) noexcept
  {
    construct_inline_empty();
    move_from(std::move(other));
  }

  shared_bytes &operator=(const shared_bytes &other)
  {
    if (this != &other)
    {
      destroy();
      construct_inline_empty();
      copy_from(other);
    }
    return *this;
  }

  shared_bytes &operator=(shared_bytes &&other) noexcept
  {
    if (this != &other)
    {
      destroy();
      construct_inline_empty();
      move_from(std::move(other));
    }
    return *this;
  }

  ~shared_bytes() { destroy(); }

  //! Construct \c n zero-initialized bytes.
  explicit shared_bytes(size_type n)
  {
    construct_inline_empty();
    if (n == 0)
      return;
    check_size(n);
    if (n <= kInlineCapacity) {
      std::memset(mStorage.mInline, 0, n);
      mSize = static_cast<std::uint32_t>(n);
    } else {
      auto cap = detail::shared_bytes_round_capacity(n);
      promote_to_heap(cap);
      std::memset(mStorage.mHeap.mShared.get(), 0, n);
      mSize = static_cast<std::uint32_t>(n);
    }
  }

  //! Construct \c n bytes each set to \c v.
  shared_bytes(size_type n, value_type v)
  {
    construct_inline_empty();
    if (n == 0)
      return;
    check_size(n);
    if (n <= kInlineCapacity) {
      std::memset(mStorage.mInline, v, n);
      mSize = static_cast<std::uint32_t>(n);
    } else {
      auto cap = detail::shared_bytes_round_capacity(n);
      promote_to_heap(cap);
      std::memset(mStorage.mHeap.mShared.get(), v, n);
      mSize = static_cast<std::uint32_t>(n);
    }
  }

  //! Iterator-range constructor.
  template<typename It,
           typename = std::enable_if_t<std::is_convertible_v<
             typename std::iterator_traits<It>::iterator_category,
             std::forward_iterator_tag>>>
  shared_bytes(It first, It last)
  {
    construct_inline_empty();
    assign(first, last);
  }

  shared_bytes(std::initializer_list<value_type> il)
  {
    construct_inline_empty();
    assign(il.begin(), il.end());
  }

  shared_bytes(const std::vector<std::uint8_t> &v)
  {
    construct_inline_empty();
    assign(v.begin(), v.end());
  }

  shared_bytes(std::vector<std::uint8_t> &&v)
  {
    construct_inline_empty();
    assign(v.begin(), v.end());
  }

  //! Construct a view of \c buf[start..start+len). When \c len fits in
  //! the inline window, the bytes are copied and the shared buffer is
  //! not aliased (so it can be released as soon as the caller drops it,
  //! and the resulting object never bumps the original buffer's
  //! refcount). When \c len exceeds the threshold, the bytes are
  //! shared zero-copy.
  static shared_bytes
  share(std::shared_ptr<std::uint8_t[]> buf, std::uint32_t start,
        std::uint32_t len)
  {
    check_size(len);
    shared_bytes r;
    if (len == 0)
      return r;
    if (len <= kInlineCapacity)
    {
      std::memcpy(r.mStorage.mInline, buf.get() + start, len);
      r.mSize = len;
      return r;
    }
    r.promote_to_heap_with_buf(std::move(buf), start, len, len);
    r.mSize = len;
    return r;
  }

  //! Construct an owned copy of \c [first, last).
  template<typename It>
  void
  assign(It first, It last)
  {
    if constexpr (std::is_convertible_v<
                    typename std::iterator_traits<It>::iterator_category,
                    std::random_access_iterator_tag>) {
      auto n = static_cast<size_type>(std::distance(first, last));
      check_size(n);
      if (n == 0) { clear(); return; }
      if (n <= kInlineCapacity) {
        destroy();
        construct_inline_empty();
        auto *dst = mStorage.mInline;
        for (size_type i = 0; i < n; ++i, ++first)
          dst[i] = static_cast<std::uint8_t>(*first);
        mSize = static_cast<std::uint32_t>(n);
        return;
      }
      auto cap = detail::shared_bytes_round_capacity(n);
      auto buf = detail::shared_bytes_alloc(cap);
      auto *dst = buf.get();
      for (size_type i = 0; i < n; ++i, ++first)
        dst[i] = static_cast<std::uint8_t>(*first);
      destroy();
      construct_inline_empty();
      promote_to_heap_with_buf(std::move(buf), 0, n, cap);
      mSize = static_cast<std::uint32_t>(n);
    } else {
      clear();
      for (; first != last; ++first)
        push_back(static_cast<std::uint8_t>(*first));
    }
  }

  void assign(size_type n, value_type v)
  {
    check_size(n);
    if (n == 0) { clear(); return; }
    if (n <= kInlineCapacity) {
      destroy();
      construct_inline_empty();
      std::memset(mStorage.mInline, v, n);
      mSize = static_cast<std::uint32_t>(n);
      return;
    }
    auto cap = detail::shared_bytes_round_capacity(n);
    auto buf = detail::shared_bytes_alloc(cap);
    std::memset(buf.get(), v, n);
    destroy();
    construct_inline_empty();
    promote_to_heap_with_buf(std::move(buf), 0, n, cap);
    mSize = static_cast<std::uint32_t>(n);
  }

  //! \name Read access
  //! @{
  size_type size() const noexcept { return mSize; }
  bool empty() const noexcept { return mSize == 0; }

  //! Visible capacity for in-place growth (heap state) or the inline
  //! window (inline state).
  size_type capacity() const noexcept
  {
    return mIsInline ? kInlineCapacity : mStorage.mHeap.mCapacity;
  }

  const_pointer data() const noexcept { return raw_data(); }

  const_reference operator[](size_type i) const noexcept
  {
    return raw_data()[i];
  }

  const_reference at(size_type i) const
  {
    if (i >= mSize)
      throw std::out_of_range("shared_bytes::at");
    return raw_data()[i];
  }

  const_reference front() const noexcept { return raw_data()[0]; }
  const_reference back() const noexcept { return raw_data()[mSize - 1]; }

  const_iterator begin() const noexcept { return raw_data(); }
  const_iterator end() const noexcept { return raw_data() + mSize; }
  const_iterator cbegin() const noexcept { return begin(); }
  const_iterator cend() const noexcept { return end(); }
  const_reverse_iterator rbegin() const noexcept
  { return const_reverse_iterator(end()); }
  const_reverse_iterator rend() const noexcept
  { return const_reverse_iterator(begin()); }
  //! @}

  //! \name Mutating access (copy-on-write for shared storage)
  //! @{
  pointer data() noexcept
  {
    if (mSize == 0)
      return nullptr;
    ensure_unique(mSize);
    return raw_data_mut();
  }

  reference operator[](size_type i) noexcept
  {
    ensure_unique(mSize);
    return raw_data_mut()[i];
  }

  reference at(size_type i)
  {
    if (i >= mSize)
      throw std::out_of_range("shared_bytes::at");
    ensure_unique(mSize);
    return raw_data_mut()[i];
  }

  reference front() noexcept { ensure_unique(mSize); return raw_data_mut()[0]; }
  reference back() noexcept
  { ensure_unique(mSize); return raw_data_mut()[mSize - 1]; }

  iterator begin() noexcept
  { if (mSize == 0) return nullptr; ensure_unique(mSize); return raw_data_mut(); }
  iterator end() noexcept
  { if (mSize == 0) return nullptr; ensure_unique(mSize); return raw_data_mut() + mSize; }
  reverse_iterator rbegin() noexcept { return reverse_iterator(end()); }
  reverse_iterator rend() noexcept { return reverse_iterator(begin()); }

  void clear() noexcept
  {
    destroy();
    construct_inline_empty();
  }

  void reserve(size_type n)
  {
    check_size(n);
    if (n <= capacity_unique())
      return;
    // Reservation grows storage: if it stays under threshold we leave
    // it inline (kInlineCapacity is already the inline capacity).
    if (n <= kInlineCapacity)
      return;
    grow_heap_to(n, mSize);
  }

  void resize(size_type n)
  {
    check_size(n);
    if (n == mSize) {
      ensure_unique(mSize);
      return;
    }
    if (n < mSize) {
      ensure_unique(n);
      mSize = static_cast<std::uint32_t>(n);
      return;
    }
    grow_for_write(n);
    std::memset(raw_data_mut() + mSize, 0, n - mSize);
    mSize = static_cast<std::uint32_t>(n);
  }

  void resize(size_type n, value_type v)
  {
    check_size(n);
    if (n == mSize) {
      ensure_unique(mSize);
      return;
    }
    if (n < mSize) {
      ensure_unique(n);
      mSize = static_cast<std::uint32_t>(n);
      return;
    }
    grow_for_write(n);
    std::memset(raw_data_mut() + mSize, v, n - mSize);
    mSize = static_cast<std::uint32_t>(n);
  }

  void push_back(value_type v)
  {
    auto needed = static_cast<size_type>(mSize) + 1;
    check_size(needed);
    grow_for_write(needed);
    raw_data_mut()[mSize] = v;
    mSize = static_cast<std::uint32_t>(needed);
  }

  template<typename... Args>
  reference emplace_back(Args &&...args)
  {
    push_back(value_type(std::forward<Args>(args)...));
    return raw_data_mut()[mSize - 1];
  }

  void pop_back() noexcept
  {
    assert(mSize > 0);
    --mSize;
  }

  void swap(shared_bytes &other) noexcept
  {
    if (this == &other) return;
    // Save other's state, replace it with ours, then put its old state
    // into ours. Done via temporary moves through stack.
    shared_bytes tmp(std::move(*this));
    *this = std::move(other);
    other = std::move(tmp);
  }

  void append(const_pointer src, size_type n)
  {
    if (n == 0)
      return;
    auto needed = static_cast<size_type>(mSize) + n;
    check_size(needed);
    grow_for_write(needed);
    std::memcpy(raw_data_mut() + mSize, src, n);
    mSize = static_cast<std::uint32_t>(needed);
  }

  //! Insert \c [first, last) at \c pos. Returns iterator to first inserted.
  template<typename It>
  iterator insert(const_iterator pos, It first, It last)
  {
    auto offset = pos ? static_cast<size_type>(pos - raw_data()) : size_type{0};
    assert(offset <= mSize);
    size_type n;
    if constexpr (std::is_convertible_v<
                    typename std::iterator_traits<It>::iterator_category,
                    std::random_access_iterator_tag>) {
      n = static_cast<size_type>(std::distance(first, last));
    } else {
      shared_bytes tail;
      tail.assign(first, last);
      return insert(pos, tail.begin(), tail.end());
    }
    if (n == 0)
      return raw_data_mut() + offset;
    auto needed = static_cast<size_type>(mSize) + n;
    check_size(needed);
    if (offset == mSize)
    {
      grow_for_write(needed);
      auto *dst = raw_data_mut() + offset;
      for (size_type i = 0; i < n; ++i, ++first)
        dst[i] = static_cast<std::uint8_t>(*first);
      mSize = static_cast<std::uint32_t>(needed);
      return raw_data_mut() + offset;
    }
    // Mid-insert: allocate a fresh buffer and stitch the three regions.
    if (needed <= kInlineCapacity) {
      // Shift via a stack temporary so we don't depend on memmove
      // behavior across union state changes.
      std::uint8_t tmp[kInlineCapacity];
      if (offset != 0)
        std::memcpy(tmp, raw_data(), offset);
      auto *src_tail = raw_data() + offset;
      auto trailing = mSize - offset;
      auto *tail_dst = tmp + offset + n;
      if (trailing != 0)
        std::memcpy(tail_dst, src_tail, trailing);
      auto *mid_dst = tmp + offset;
      for (size_type i = 0; i < n; ++i, ++first)
        mid_dst[i] = static_cast<std::uint8_t>(*first);
      destroy();
      construct_inline_empty();
      std::memcpy(mStorage.mInline, tmp, needed);
      mSize = static_cast<std::uint32_t>(needed);
      return mStorage.mInline + offset;
    }
    auto cap = detail::shared_bytes_round_capacity(needed);
    auto buf = detail::shared_bytes_alloc(cap);
    if (offset != 0)
      std::memcpy(buf.get(), raw_data(), offset);
    if (mSize > offset)
      std::memcpy(buf.get() + offset + n, raw_data() + offset, mSize - offset);
    auto *mid = buf.get() + offset;
    for (size_type i = 0; i < n; ++i, ++first)
      mid[i] = static_cast<std::uint8_t>(*first);
    destroy();
    construct_inline_empty();
    promote_to_heap_with_buf(std::move(buf), 0, needed, cap);
    mSize = static_cast<std::uint32_t>(needed);
    return mStorage.mHeap.mShared.get() + offset;
  }

  iterator insert(const_iterator pos, size_type count, value_type v)
  {
    auto offset = pos ? static_cast<size_type>(pos - raw_data()) : size_type{0};
    assert(offset <= mSize);
    if (count == 0)
      return raw_data_mut() + offset;
    auto needed = static_cast<size_type>(mSize) + count;
    check_size(needed);
    if (offset == mSize) {
      grow_for_write(needed);
      std::memset(raw_data_mut() + offset, v, count);
      mSize = static_cast<std::uint32_t>(needed);
      return raw_data_mut() + offset;
    }
    if (needed <= kInlineCapacity) {
      std::uint8_t tmp[kInlineCapacity];
      if (offset != 0)
        std::memcpy(tmp, raw_data(), offset);
      if (mSize > offset)
        std::memcpy(tmp + offset + count, raw_data() + offset, mSize - offset);
      std::memset(tmp + offset, v, count);
      destroy();
      construct_inline_empty();
      std::memcpy(mStorage.mInline, tmp, needed);
      mSize = static_cast<std::uint32_t>(needed);
      return mStorage.mInline + offset;
    }
    auto cap = detail::shared_bytes_round_capacity(needed);
    auto buf = detail::shared_bytes_alloc(cap);
    if (offset != 0)
      std::memcpy(buf.get(), raw_data(), offset);
    if (mSize > offset)
      std::memcpy(buf.get() + offset + count, raw_data() + offset, mSize - offset);
    std::memset(buf.get() + offset, v, count);
    destroy();
    construct_inline_empty();
    promote_to_heap_with_buf(std::move(buf), 0, needed, cap);
    mSize = static_cast<std::uint32_t>(needed);
    return mStorage.mHeap.mShared.get() + offset;
  }

  iterator insert(const_iterator pos, value_type v)
  {
    return insert(pos, size_type{1}, v);
  }
  //! @}

  //! Strong reference count of the backing buffer when in shared state.
  //! Inline storage returns 1 so callers cannot detect a difference.
  long use_count() const noexcept
  {
    return mIsInline ? 1 : mStorage.mHeap.mShared.use_count();
  }

  friend bool
  operator==(const shared_bytes &a, const shared_bytes &b) noexcept
  {
    return a.mSize == b.mSize &&
           (a.mSize == 0 ||
            std::memcmp(a.raw_data(), b.raw_data(), a.mSize) == 0);
  }
  friend std::strong_ordering
  operator<=>(const shared_bytes &a, const shared_bytes &b) noexcept
  {
    auto common = std::min(a.mSize, b.mSize);
    if (common != 0) {
      int c = std::memcmp(a.raw_data(), b.raw_data(), common);
      if (c < 0) return std::strong_ordering::less;
      if (c > 0) return std::strong_ordering::greater;
    }
    return a.mSize <=> b.mSize;
  }

private:
  struct Heap {
    std::shared_ptr<std::uint8_t[]> mShared;
    std::uint32_t mStart;
    std::uint32_t mCapacity;
  };

  union Storage {
    std::uint8_t mInline[kInlineCapacity];
    Heap mHeap;
    Storage() {}
    ~Storage() {}
  };

  Storage mStorage;
  std::uint32_t mSize = 0;
  bool mIsInline = true;

  // ---- internal helpers -------------------------------------------------

  //! Initialize this object as empty inline storage. Assumes the previous
  //! state has already been destroyed.
  void construct_inline_empty() noexcept
  {
    mIsInline = true;
    mSize = 0;
    // Inline buffer left uninitialized; size==0 means it's never read.
  }

  //! Tear down any heap-state non-trivial members. Leaves the object in
  //! an undefined-discriminant state; caller must re-initialize.
  void destroy() noexcept
  {
    if (!mIsInline)
      mStorage.mHeap.~Heap();
  }

  //! Pointer to the current bytes (read-only).
  const_pointer raw_data() const noexcept
  {
    if (mIsInline)
      return mStorage.mInline;
    return mStorage.mHeap.mShared.get() + mStorage.mHeap.mStart;
  }

  //! Pointer to the current bytes assuming we already verified uniqueness.
  pointer raw_data_mut() noexcept
  {
    if (mIsInline)
      return mStorage.mInline;
    return mStorage.mHeap.mShared.get() + mStorage.mHeap.mStart;
  }

  //! Capacity available for mutation if we currently own a unique buffer.
  size_type capacity_unique() const noexcept
  {
    if (mIsInline)
      return kInlineCapacity;
    return (mStorage.mHeap.mShared.use_count() == 1) ? mStorage.mHeap.mCapacity
                                                     : mSize;
  }

  //! Transition into the heap representation with a fresh allocation of
  //! \c cap bytes. Caller is responsible for setting mSize after copying
  //! whatever payload they need.
  void promote_to_heap(size_type cap)
  {
    assert(mIsInline);
    auto buf = detail::shared_bytes_alloc(cap);
    if (mSize > 0)
      std::memcpy(buf.get(), mStorage.mInline, mSize);
    // mInline becomes inactive — switch the union discriminant by
    // placement-new'ing the heap state.
    ::new (&mStorage.mHeap) Heap{std::move(buf), 0,
                                 static_cast<std::uint32_t>(cap)};
    mIsInline = false;
  }

  //! Transition into the heap representation with a caller-provided buffer.
  void promote_to_heap_with_buf(std::shared_ptr<std::uint8_t[]> buf,
                                std::uint32_t start, std::uint32_t /*size*/,
                                std::size_t cap)
  {
    assert(mIsInline);
    ::new (&mStorage.mHeap) Heap{std::move(buf), start,
                                 static_cast<std::uint32_t>(cap)};
    mIsInline = false;
  }

  //! Ensure we have unique writable storage for at least \c needed bytes
  //! starting at offset 0 of the visible window. Preserves \c mSize.
  void ensure_unique(size_type needed)
  {
    if (mIsInline)
      return;
    if (mStorage.mHeap.mShared.use_count() == 1 &&
        needed <= mStorage.mHeap.mCapacity)
      return;
    // Reallocate: copy our visible bytes into a fresh exclusive buffer.
    size_type cap = std::max<size_type>(needed, mSize);
    cap = detail::shared_bytes_round_capacity(cap);
    auto buf = detail::shared_bytes_alloc(cap);
    if (mSize > 0)
      std::memcpy(buf.get(), raw_data(), mSize);
    // destroy old heap state then in-place rebuild a heap state; mSize is
    // preserved across the transition (it lives outside the union).
    destroy();
    ::new (&mStorage.mHeap) Heap{std::move(buf), 0,
                                 static_cast<std::uint32_t>(cap)};
    mIsInline = false;
  }

  //! Ensure writable storage with at least \c needed total capacity (in
  //! the visible window), possibly transitioning inline→heap or
  //! reallocating shared storage.
  void grow_for_write(size_type needed)
  {
    if (mIsInline) {
      if (needed <= kInlineCapacity)
        return;
      // Promote to heap; promote_to_heap copies mSize bytes from the
      // inline buffer into the fresh allocation.
      auto cap = detail::shared_bytes_round_capacity(needed);
      promote_to_heap(cap);
      return;
    }
    if (mStorage.mHeap.mShared.use_count() == 1 &&
        needed <= mStorage.mHeap.mCapacity)
      return;
    grow_heap_to(needed, mSize);
  }

  //! Reallocate shared state into a fresh buffer with at least \c needed
  //! visible capacity, preserving the first \c preserve bytes of the
  //! current visible window. \c mSize is left unchanged.
  void grow_heap_to(size_type needed, size_type preserve)
  {
    auto cap = detail::shared_bytes_round_capacity(needed);
    auto buf = detail::shared_bytes_alloc(cap);
    if (preserve != 0)
      std::memcpy(buf.get(), raw_data(), preserve);
    destroy();
    ::new (&mStorage.mHeap) Heap{std::move(buf), 0,
                                 static_cast<std::uint32_t>(cap)};
    mIsInline = false;
  }

  // ---- copy/move helpers ------------------------------------------------

  void copy_from(const shared_bytes &other)
  {
    if (other.mIsInline) {
      if (other.mSize > 0)
        std::memcpy(mStorage.mInline, other.mStorage.mInline, other.mSize);
      mSize = other.mSize;
      return;
    }
    // Other is heap: alias via shared_ptr copy (O(1) clone).
    ::new (&mStorage.mHeap) Heap{other.mStorage.mHeap.mShared,
                                 other.mStorage.mHeap.mStart,
                                 other.mStorage.mHeap.mCapacity};
    mIsInline = false;
    mSize = other.mSize;
  }

  void move_from(shared_bytes &&other) noexcept
  {
    if (other.mIsInline) {
      if (other.mSize > 0)
        std::memcpy(mStorage.mInline, other.mStorage.mInline, other.mSize);
      mSize = other.mSize;
    } else {
      ::new (&mStorage.mHeap) Heap{std::move(other.mStorage.mHeap.mShared),
                                   other.mStorage.mHeap.mStart,
                                   other.mStorage.mHeap.mCapacity};
      mIsInline = false;
      mSize = other.mSize;
    }
    other.destroy();
    other.construct_inline_empty();
  }
};

template<std::uint32_t MAX> inline void
swap(shared_bytes<MAX> &a, shared_bytes<MAX> &b) noexcept
{
  a.swap(b);
}

//! Type trait for detecting whether \c T is some instantiation of
//! \c shared_bytes<N>.
template<typename T> struct is_shared_bytes : std::false_type {};
template<std::uint32_t N>
struct is_shared_bytes<shared_bytes<N>> : std::true_type {};
template<typename T>
inline constexpr bool is_shared_bytes_v = is_shared_bytes<T>::value;

template<std::uint32_t MAX>
struct xdr_traits<shared_bytes<MAX>> {
  static constexpr const bool valid = true;
  static constexpr const bool xdr_defined = true;
  static constexpr const bool is_bytes = true;
  static constexpr const bool is_class = false;
  static constexpr const bool is_enum = false;
  static constexpr const bool is_container = false;
  static constexpr const bool is_numeric = false;
  static constexpr const bool is_struct = false;
  static constexpr const bool is_union = false;
  static constexpr const bool has_fixed_size = false;
  static constexpr const bool variable_nelem = true;
  static constexpr std::size_t
  serial_size(const shared_bytes<MAX> &a)
  {
    return (std::size_t(a.size()) + std::size_t(7)) & ~std::size_t(3);
  }
};

} // namespace xdr

#endif // !_XDRPP_SHARED_BYTES_H_HEADER_INCLUDED_
