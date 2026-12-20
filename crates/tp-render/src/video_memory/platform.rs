//! Windows local-memory budget on the same adapter and node as the renderer.
use super::Reading;
use windows::Win32::{
    Foundation::LUID,
    Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3, IDXGIFactory4,
    },
};

pub(super) struct Probe {
    adapter: IDXGIAdapter3,
    node: u32,
    capacity: u64,
    discrete: bool,
}

impl Probe {
    pub(super) fn open(active: &wgpu::Adapter) -> Option<Self> {
        let info = active.get_info();
        // SAFETY: the HAL handles stay borrowed only for the queries below.
        // Never destroy or submit work through the underlying device.
        let (adapter, node) = unsafe {
            match info.backend {
                wgpu::Backend::Dx12 => {
                    let native = active.as_hal::<wgpu::hal::api::Dx12>()?;
                    let raw: &IDXGIAdapter3 = native.raw_adapter();
                    (raw.clone(), 0)
                }
                wgpu::Backend::Vulkan => {
                    let native = active.as_hal::<wgpu::hal::api::Vulkan>()?;
                    let shared = native.shared_instance();
                    let vk = shared.raw_instance();
                    let physical = native.raw_physical_device();
                    if shared.instance_api_version() < ash::vk::API_VERSION_1_1
                        || vk.get_physical_device_properties(physical).api_version < ash::vk::API_VERSION_1_1
                    {
                        return None;
                    }
                    let mut id = ash::vk::PhysicalDeviceIDProperties::default();
                    let mut props = ash::vk::PhysicalDeviceProperties2::default().push_next(&mut id);
                    vk.get_physical_device_properties2(physical, &mut props);
                    if id.device_luid_valid == 0 || !id.device_node_mask.is_power_of_two() {
                        return None;
                    }
                    let luid = LUID {
                        LowPart: u32::from_ne_bytes(id.device_luid[..4].try_into().ok()?),
                        HighPart: i32::from_ne_bytes(id.device_luid[4..].try_into().ok()?),
                    };
                    let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
                    let adapter: IDXGIAdapter3 = factory.EnumAdapterByLuid(luid).ok()?;
                    (adapter, id.device_node_mask.trailing_zeros())
                }
                _ => return None,
            }
        };
        // SAFETY: an owned adapter reference obtained from DXGI or the active HAL.
        let desc = unsafe { adapter.GetDesc1().ok()? };
        let capacity = (desc.DedicatedVideoMemory as u64) >> 20;
        let discrete = info.device_type == wgpu::DeviceType::DiscreteGpu;
        Some(Self {
            adapter,
            node,
            capacity,
            discrete,
        })
    }

    pub(super) fn read(&self) -> Option<Reading> {
        let mut data = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: valid local adapter, single selected node and writable output.
        unsafe {
            self.adapter
                .QueryVideoMemoryInfo(self.node, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut data)
                .ok()?;
        }
        let budget = data.Budget >> 20;
        Some(Reading {
            capacity: self.capacity,
            discrete: self.discrete,
            budget,
            used: data.CurrentUsage.div_ceil(1 << 20),
        })
    }
}
