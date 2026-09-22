#pragma once

// RAII wrappers around cudaStream_t / cudaEvent_t for callers who want to manage their own
// streams (e.g. to overlap independent engines). Engine manages its own internally; these
// exist for the public API surface described in cutc/compiler.hpp.
#include <cutc/runtime/types.hpp>

namespace cutc {

class Stream {
 public:
  Stream();
  ~Stream();
  Stream(Stream&&) noexcept;
  Stream& operator=(Stream&&) noexcept;
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;

  [[nodiscard]] StreamHandle get() const noexcept { return handle_; }
  operator StreamHandle() const noexcept { return handle_; }  // NOLINT(google-explicit-constructor)
  void synchronize() const;

 private:
  StreamHandle handle_ = nullptr;
};

class Event {
 public:
  Event();
  ~Event();
  Event(Event&&) noexcept;
  Event& operator=(Event&&) noexcept;
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;

  void record(StreamHandle stream = nullptr) const;
  void synchronize() const;
  [[nodiscard]] EventHandle get() const noexcept { return handle_; }

 private:
  EventHandle handle_ = nullptr;
};

// Milliseconds between two recorded events (start must have been recorded before end).
[[nodiscard]] float elapsed_ms(const Event& start, const Event& end);

}  // namespace cutc
