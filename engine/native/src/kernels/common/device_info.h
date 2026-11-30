#pragma once

#include "core/device.h"

namespace ingine::kernels {

struct DeviceInfo {
  int cc;
  int sms;
};

inline DeviceInfo current_device_info() {
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  static thread_local int cached_device = -1;
  static thread_local DeviceInfo info{};
  if (device != cached_device) {
    int major = 0, minor = 0, sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    info = {major * 10 + minor, sms};
    cached_device = device;
  }
  return info;
}

inline int device_sm_count() { return current_device_info().sms; }

}  // namespace ingine::kernels
