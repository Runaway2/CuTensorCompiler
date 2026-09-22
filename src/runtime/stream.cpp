#include <cutc/runtime/stream.hpp>

#include <utility>

#include <cutc/runtime/cuda_check.hpp>

namespace cutc {

Stream::Stream() { CUDA_CHECK(cudaStreamCreate(reinterpret_cast<cudaStream_t*>(&handle_))); }
Stream::~Stream() {
  if (handle_) CUDA_CHECK_NOEXCEPT(cudaStreamDestroy(reinterpret_cast<cudaStream_t>(handle_)));
}
Stream::Stream(Stream&& o) noexcept : handle_(std::exchange(o.handle_, nullptr)) {}
Stream& Stream::operator=(Stream&& o) noexcept {
  if (this != &o) {
    if (handle_) CUDA_CHECK_NOEXCEPT(cudaStreamDestroy(reinterpret_cast<cudaStream_t>(handle_)));
    handle_ = std::exchange(o.handle_, nullptr);
  }
  return *this;
}
void Stream::synchronize() const { CUDA_CHECK(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(handle_))); }

Event::Event() { CUDA_CHECK(cudaEventCreate(reinterpret_cast<cudaEvent_t*>(&handle_))); }
Event::~Event() {
  if (handle_) CUDA_CHECK_NOEXCEPT(cudaEventDestroy(reinterpret_cast<cudaEvent_t>(handle_)));
}
Event::Event(Event&& o) noexcept : handle_(std::exchange(o.handle_, nullptr)) {}
Event& Event::operator=(Event&& o) noexcept {
  if (this != &o) {
    if (handle_) CUDA_CHECK_NOEXCEPT(cudaEventDestroy(reinterpret_cast<cudaEvent_t>(handle_)));
    handle_ = std::exchange(o.handle_, nullptr);
  }
  return *this;
}
void Event::record(StreamHandle stream) const {
  CUDA_CHECK(cudaEventRecord(reinterpret_cast<cudaEvent_t>(handle_), reinterpret_cast<cudaStream_t>(stream)));
}
void Event::synchronize() const { CUDA_CHECK(cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(handle_))); }

float elapsed_ms(const Event& start, const Event& end) {
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, reinterpret_cast<cudaEvent_t>(start.get()), reinterpret_cast<cudaEvent_t>(end.get())));
  return ms;
}

}  // namespace cutc
