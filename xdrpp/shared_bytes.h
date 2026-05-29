// -*- C++ -*-

/** \file shared_bytes.h
 *
 * A reference-counted, copy-on-write byte container that is API-compatible
 * with the read/write parts of \c std::vector<std::uint8_t> used by xdrpp's
 * \c opaque_vec.
 *
 * The point of this type is to make two operations cheap for large
 * variable-length XDR \c opaque<> fields (Wasm blobs, contract data, etc.):
 *
 *   - **Clone** is O(1): bumping a \c std::shared_ptr refcount plus copying
 *     a few \c uint32_t fields. The bytes are never copied. Cloning a decoded
 *     XDR structure that carries a large \c opaque_vec therefore does not
 *     copy the payload.
 *
 *   - **Decode** can be zero-copy: when the input archive holds a
 *     \c std::shared_ptr to the underlying input buffer, an \c opaque<>
 *     read can be turned into a view that shares that buffer rather than
 *     a fresh allocation + memcpy.
 *
 * Mutation is supported via the same set of methods that \c std::vector
 * provides (\c resize, \c push_back, \c assign, mutable \c data()/operator[],
 * etc.). The first such mutation on a shared buffer triggers a clone of the
 * visible window into a freshly-allocated, uniquely-owned buffer, after which
 * further mutations behave as on \c std::vector.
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
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace xdr {

template<typename T> struct xdr_traits;

namespace detail {

// Round up to the next power of two (with a small floor) for growth.
inline std::size_t
shared_bytes_round_capacity(std::size_t n)
{
  std::size_t cap = 16;
  while (cap < n)
    cap <<= 1;
  return cap;
}

// Allocate a uniquely-owned shared_ptr to an uninitialized byte buffer of
// length \c n.
inline std::shared_ptr<std::uint8_t[]>
shared_bytes_alloc(std::size_t n)
{
  // std::make_shared<T[]>(n) is C++20 and allocates a single combined block.
  return std::shared_ptr<std::uint8_t[]>(new std::uint8_t[n]);
}

} // namespace detail

//! A copy-on-write byte container that shares its storage via
//! \c std::shared_ptr. Used as the storage type for \c opaque_vec.
//!
//! The visible window into the shared buffer is \c data()[0..size()). The
//! capacity available for growth without reallocation is \c capacity(),
//! measured from \c data().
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

  static constexpr std::uint32_t max_size() noexcept { return MAX; }

  static void check_size(size_type n)
  {
    if (n > max_size())
      throw std::length_error("shared_bytes overflow");
  }

  shared_bytes() noexcept = default;
  shared_bytes(const shared_bytes &) = default;
  shared_bytes(shared_bytes &&) noexcept = default;
  shared_bytes &operator=(const shared_bytes &) = default;
  shared_bytes &operator=(shared_bytes &&) noexcept = default;
  ~shared_bytes() = default;

  //! Construct from \c n zero-initialized bytes.
  explicit shared_bytes(size_type n)
  {
    if (n == 0)
      return;
    check_size(n);
    auto cap = detail::shared_bytes_round_capacity(n);
    mBuf = detail::shared_bytes_alloc(cap);
    std::memset(mBuf.get(), 0, n);
    mSize = static_cast<std::uint32_t>(n);
    mCapacity = static_cast<std::uint32_t>(cap);
  }

  //! Construct \c n bytes each set to \c v.
  shared_bytes(size_type n, value_type v)
  {
    if (n == 0)
      return;
    check_size(n);
    auto cap = detail::shared_bytes_round_capacity(n);
    mBuf = detail::shared_bytes_alloc(cap);
    std::memset(mBuf.get(), v, n);
    mSize = static_cast<std::uint32_t>(n);
    mCapacity = static_cast<std::uint32_t>(cap);
  }

  //! Iterator-range constructor. Accepts any forward iterator with a
  //! \c value_type convertible to \c std::uint8_t.
  template<typename It,
           typename = std::enable_if_t<std::is_convertible_v<
             typename std::iterator_traits<It>::iterator_category,
             std::forward_iterator_tag>>>
  shared_bytes(It first, It last)
  {
    assign(first, last);
  }

  //! Initializer-list constructor.
  shared_bytes(std::initializer_list<value_type> il)
  {
    assign(il.begin(), il.end());
  }

  //! Convert from \c std::vector<std::uint8_t> (copying its bytes).
  shared_bytes(const std::vector<std::uint8_t> &v)
  {
    assign(v.begin(), v.end());
  }

  //! Convert from \c std::vector<std::uint8_t> (moving its bytes if able).
  //! Currently performs a copy; kept for API compatibility with
  //! \c std::vector-accepting constructors.
  shared_bytes(std::vector<std::uint8_t> &&v)
  {
    assign(v.begin(), v.end());
  }

  //! Construct a zero-copy view of \c buf[start..start+len). The bytes are
  //! shared with the caller; further clones do not copy. The view is
  //! immutable until a mutating call triggers materialization.
  static shared_bytes
  share(std::shared_ptr<std::uint8_t[]> buf, std::uint32_t start,
        std::uint32_t len)
  {
    check_size(len);
    shared_bytes r;
    if (len != 0) {
      r.mBuf = std::move(buf);
      r.mStart = start;
      r.mSize = len;
      // The shared region is treated as having capacity = mSize; any growth
      // forces a re-allocation. This is the conservative choice (we don't
      // know how much of buf is available past start+len).
      r.mCapacity = len;
    }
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
      if (n == 0) {
        clear();
        return;
      }
      auto cap = detail::shared_bytes_round_capacity(n);
      auto buf = detail::shared_bytes_alloc(cap);
      auto *dst = buf.get();
      for (size_type i = 0; i < n; ++i, ++first)
        dst[i] = static_cast<std::uint8_t>(*first);
      mBuf = std::move(buf);
      mStart = 0;
      mSize = static_cast<std::uint32_t>(n);
      mCapacity = static_cast<std::uint32_t>(cap);
    } else {
      clear();
      for (; first != last; ++first)
        push_back(static_cast<std::uint8_t>(*first));
    }
  }

  void
  assign(size_type n, value_type v)
  {
    check_size(n);
    if (n == 0) {
      clear();
      return;
    }
    auto cap = detail::shared_bytes_round_capacity(n);
    auto buf = detail::shared_bytes_alloc(cap);
    std::memset(buf.get(), v, n);
    mBuf = std::move(buf);
    mStart = 0;
    mSize = static_cast<std::uint32_t>(n);
    mCapacity = static_cast<std::uint32_t>(cap);
  }

  //! \name Read access
  //! @{
  size_type size() const noexcept { return mSize; }
  bool empty() const noexcept { return mSize == 0; }
  size_type capacity() const noexcept { return mCapacity; }

  const_pointer data() const noexcept
  {
    return mBuf ? mBuf.get() + mStart : nullptr;
  }

  const_reference operator[](size_type i) const noexcept
  {
    return mBuf.get()[mStart + i];
  }

  const_reference at(size_type i) const
  {
    if (i >= mSize)
      throw std::out_of_range("shared_bytes::at");
    return mBuf.get()[mStart + i];
  }

  const_reference front() const noexcept { return mBuf.get()[mStart]; }
  const_reference back() const noexcept
  {
    return mBuf.get()[mStart + mSize - 1];
  }

  const_iterator begin() const noexcept { return data(); }
  const_iterator end() const noexcept
  {
    return data() ? data() + mSize : nullptr;
  }
  const_iterator cbegin() const noexcept { return begin(); }
  const_iterator cend() const noexcept { return end(); }
  const_reverse_iterator rbegin() const noexcept
  {
    return const_reverse_iterator(end());
  }
  const_reverse_iterator rend() const noexcept
  {
    return const_reverse_iterator(begin());
  }
  //! @}

  //! \name Mutating access (copy-on-write)
  //! @{
  pointer data() noexcept
  {
    if (mSize == 0)
      return nullptr;
    ensure_unique(mSize);
    return mBuf.get() + mStart;
  }

  reference operator[](size_type i) noexcept
  {
    ensure_unique(mSize);
    return mBuf.get()[mStart + i];
  }

  reference at(size_type i)
  {
    if (i >= mSize)
      throw std::out_of_range("shared_bytes::at");
    ensure_unique(mSize);
    return mBuf.get()[mStart + i];
  }

  reference front() noexcept
  {
    ensure_unique(mSize);
    return mBuf.get()[mStart];
  }
  reference back() noexcept
  {
    ensure_unique(mSize);
    return mBuf.get()[mStart + mSize - 1];
  }

  iterator begin() noexcept { return data(); }
  iterator end() noexcept { return data() ? data() + mSize : nullptr; }
  reverse_iterator rbegin() noexcept { return reverse_iterator(end()); }
  reverse_iterator rend() noexcept { return reverse_iterator(begin()); }

  void clear() noexcept
  {
    mBuf.reset();
    mStart = 0;
    mSize = 0;
    mCapacity = 0;
  }

  void reserve(size_type n)
  {
    check_size(n);
    if (n <= mCapacity && mBuf && mBuf.use_count() == 1)
      return;
    if (n <= mSize) {
      // Caller is reserving less than current size; just ensure uniqueness.
      ensure_unique(mSize);
      return;
    }
    reallocate(n, mSize);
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
    reallocate(n, mSize);
    std::memset(mBuf.get() + mStart + mSize, 0, n - mSize);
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
    reallocate(n, mSize);
    std::memset(mBuf.get() + mStart + mSize, v, n - mSize);
    mSize = static_cast<std::uint32_t>(n);
  }

  void push_back(value_type v)
  {
    auto needed = static_cast<size_type>(mSize) + 1;
    check_size(needed);
    if (mBuf && mBuf.use_count() == 1 && needed <= mCapacity) {
      mBuf.get()[mStart + mSize] = v;
    } else {
      reallocate(needed, mSize);
      mBuf.get()[mStart + mSize] = v;
    }
    mSize = static_cast<std::uint32_t>(needed);
  }

  //! \c emplace_back is an alias for \c push_back since \c value_type is
  //! a scalar. Returns a reference to the inserted element.
  template<typename... Args>
  reference emplace_back(Args &&...args)
  {
    push_back(value_type(std::forward<Args>(args)...));
    return mBuf.get()[mStart + mSize - 1];
  }

  void pop_back() noexcept
  {
    assert(mSize > 0);
    --mSize;
  }

  //! Insert \c [first, last) at position \c pos. Returns an iterator to
  //! the first inserted byte (or \c pos if the range is empty).
  template<typename It>
  iterator insert(const_iterator pos, It first, It last)
  {
    auto offset =
      pos ? static_cast<size_type>(pos - (mBuf.get() + mStart)) : size_type{0};
    assert(offset <= mSize);
    size_type n;
    if constexpr (std::is_convertible_v<
                    typename std::iterator_traits<It>::iterator_category,
                    std::random_access_iterator_tag>) {
      n = static_cast<size_type>(std::distance(first, last));
    } else {
      // Fall back to single-element appends, which handle non-random-access
      // iterators correctly even if less efficiently.
      shared_bytes tail;
      tail.assign(first, last);
      return insert(pos, tail.begin(), tail.end());
    }
    if (n == 0)
      return mBuf ? mBuf.get() + mStart + offset : nullptr;
    auto needed = static_cast<size_type>(mSize) + n;
    check_size(needed);
    // Always reallocate when inserting in the middle: it keeps the
    // implementation simple, and stellar-core's insert call sites are
    // either at the beginning of an empty buffer or at the end.
    if (!mBuf || mBuf.use_count() != 1 || needed > mCapacity || offset != mSize) {
      auto cap = detail::shared_bytes_round_capacity(needed);
      auto buf = detail::shared_bytes_alloc(cap);
      if (mBuf) {
        if (offset != 0)
          std::memcpy(buf.get(), mBuf.get() + mStart, offset);
        if (mSize > offset)
          std::memcpy(buf.get() + offset + n, mBuf.get() + mStart + offset,
                      mSize - offset);
      }
      auto *dst = buf.get() + offset;
      for (size_type i = 0; i < n; ++i, ++first)
        dst[i] = static_cast<std::uint8_t>(*first);
      mBuf = std::move(buf);
      mStart = 0;
      mCapacity = static_cast<std::uint32_t>(cap);
    } else {
      auto *dst = mBuf.get() + mStart + mSize;
      for (size_type i = 0; i < n; ++i, ++first)
        dst[i] = static_cast<std::uint8_t>(*first);
    }
    mSize = static_cast<std::uint32_t>(needed);
    return mBuf.get() + mStart + offset;
  }

  //! Insert \c count copies of \c v at position \c pos.
  iterator insert(const_iterator pos, size_type count, value_type v)
  {
    auto offset =
      pos ? static_cast<size_type>(pos - (mBuf.get() + mStart)) : size_type{0};
    assert(offset <= mSize);
    if (count == 0)
      return mBuf ? mBuf.get() + mStart + offset : nullptr;
    auto needed = static_cast<size_type>(mSize) + count;
    check_size(needed);
    if (!mBuf || mBuf.use_count() != 1 || needed > mCapacity ||
        offset != mSize) {
      auto cap = detail::shared_bytes_round_capacity(needed);
      auto buf = detail::shared_bytes_alloc(cap);
      if (mBuf) {
        if (offset != 0)
          std::memcpy(buf.get(), mBuf.get() + mStart, offset);
        if (mSize > offset)
          std::memcpy(buf.get() + offset + count,
                      mBuf.get() + mStart + offset, mSize - offset);
      }
      std::memset(buf.get() + offset, v, count);
      mBuf = std::move(buf);
      mStart = 0;
      mCapacity = static_cast<std::uint32_t>(cap);
    } else {
      std::memset(mBuf.get() + mStart + mSize, v, count);
    }
    mSize = static_cast<std::uint32_t>(needed);
    return mBuf.get() + mStart + offset;
  }

  //! Insert a single byte at \c pos.
  iterator insert(const_iterator pos, value_type v)
  {
    return insert(pos, size_type{1}, v);
  }

  void swap(shared_bytes &other) noexcept
  {
    using std::swap;
    swap(mBuf, other.mBuf);
    swap(mStart, other.mStart);
    swap(mSize, other.mSize);
    swap(mCapacity, other.mCapacity);
  }

  //! Insert \c n bytes \c v at the end. Convenience for filling.
  void
  append(const_pointer src, size_type n)
  {
    auto needed = static_cast<size_type>(mSize) + n;
    check_size(needed);
    if (n == 0)
      return;
    if (!mBuf || mBuf.use_count() != 1 || needed > mCapacity)
      reallocate(needed, mSize);
    std::memcpy(mBuf.get() + mStart + mSize, src, n);
    mSize = static_cast<std::uint32_t>(needed);
  }
  //! @}

  //! Return the strong reference count of the underlying buffer. Intended
  //! for tests that assert sharing rather than copying.
  long use_count() const noexcept { return mBuf.use_count(); }

  //! \name Comparisons (by content)
  //! @{
  friend bool
  operator==(const shared_bytes &a, const shared_bytes &b) noexcept
  {
    return a.mSize == b.mSize &&
           (a.mSize == 0 ||
            std::memcmp(a.data(), b.data(), a.mSize) == 0);
  }
  friend std::strong_ordering
  operator<=>(const shared_bytes &a, const shared_bytes &b) noexcept
  {
    auto common = std::min(a.mSize, b.mSize);
    if (common != 0) {
      int c = std::memcmp(a.data(), b.data(), common);
      if (c < 0)
        return std::strong_ordering::less;
      if (c > 0)
        return std::strong_ordering::greater;
    }
    return a.mSize <=> b.mSize;
  }
  //! @}

private:
  // Replace the backing buffer with a uniquely-owned allocation of the
  // requested logical size \c n (capacity is rounded up). Preserves the
  // first \c preserve bytes of the current visible window.
  void reallocate(size_type n, std::uint32_t preserve)
  {
    auto cap = detail::shared_bytes_round_capacity(n);
    auto buf = detail::shared_bytes_alloc(cap);
    if (preserve != 0 && mBuf)
      std::memcpy(buf.get(), mBuf.get() + mStart, preserve);
    mBuf = std::move(buf);
    mStart = 0;
    mCapacity = static_cast<std::uint32_t>(cap);
  }

  // Ensure the backing buffer is uniquely owned and that at least \c needed
  // bytes from \c mStart are addressable. After this returns, it is safe
  // to write to mBuf.get()[mStart .. mStart + needed) without observers
  // seeing the changes.
  void ensure_unique(size_type needed)
  {
    if (mBuf && mBuf.use_count() == 1 && needed <= mCapacity)
      return;
    if (needed == 0)
      return;
    reallocate(std::max<size_type>(needed, mSize), mSize);
  }

  std::shared_ptr<std::uint8_t[]> mBuf{};
  std::uint32_t mStart = 0;
  std::uint32_t mSize = 0;
  std::uint32_t mCapacity = 0;
};

template<std::uint32_t MAX> inline void
swap(shared_bytes<MAX> &a, shared_bytes<MAX> &b) noexcept
{
  a.swap(b);
}

//! Type trait for detecting whether \c T is some instantiation of
//! \c shared_bytes<N>. Used by the shared-buffer decoder to gate the
//! zero-copy fast path.
template<typename T> struct is_shared_bytes : std::false_type {};
template<std::uint32_t N>
struct is_shared_bytes<shared_bytes<N>> : std::true_type {};
template<typename T>
inline constexpr bool is_shared_bytes_v = is_shared_bytes<T>::value;

//! \cond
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
//! \endcond

} // namespace xdr

#endif // !_XDRPP_SHARED_BYTES_H_HEADER_INCLUDED_
