package com.hellblazer.luciferase.gpu.test.examples;

import com.hellblazer.luciferase.gpu.test.CICompatibleGPUTest;
import com.hellblazer.luciferase.gpu.test.MockPlatform;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.DisabledIfEnvironmentVariable;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.List;

import static org.lwjgl.opencl.CL11.CL_DEVICE_TYPE_ALL;
import static org.lwjgl.opencl.CL11.CL_DEVICE_TYPE_GPU;
import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeFalse;

/**
 * Example test class demonstrating the GPU testing framework.
 * Shows how to use the framework for practical GPU compute testing.
 */
@DisabledIfEnvironmentVariable(named = "CI", matches = "true", disabledReason = "OpenCL not available in CI")
class BasicGPUComputeTest extends CICompatibleGPUTest {
    
    private static final Logger log = LoggerFactory.getLogger(BasicGPUComputeTest.class);
    
    @Test
    void testPlatformDiscovery() {
        for (var platform : realPlatforms()) {
            assertNotEquals(0L, platform.platformId());
            assertFalse(platform.name().isBlank(), "platform without a name");
            assertFalse(platform.vendor().isBlank(), "platform without a vendor");
            assertTrue(platform.version().startsWith("OpenCL "), platform.version());
        }
    }

    @Test
    void testDeviceDiscovery() {
        var platform = realPlatforms().get(0).platformId();
        var all = discoverDevices(platform, CL_DEVICE_TYPE_ALL);
        assumeFalse(all.isEmpty(), "no OpenCL device");

        for (var device : all) {
            assertNotEquals(0L, device.deviceId());
            assertFalse(device.name().isBlank(), "device without a name");
            assertFalse(device.name().contains("\0"), "device name holds the terminator");
            assertTrue(device.computeUnits() > 0, device.toString());
            assertTrue(device.maxMemAllocSize() > 0 && device.maxMemAllocSize() <= device.globalMemSize(),
                       device.toString());
        }
        assertEquals(all.stream().filter(DeviceInfo::isGPU).map(DeviceInfo::deviceId).toList(),
                     discoverDevices(platform, CL_DEVICE_TYPE_GPU).stream().map(DeviceInfo::deviceId).toList(),
                     "the GPU filter and the device types disagree");
    }

    /** The helper reads the result back and compares every element. */
    @Test
    void testGPUVectorAddition() {
        var platform = realPlatforms().get(0).platformId();
        var gpus = discoverDevices(platform, CL_DEVICE_TYPE_GPU);
        assumeFalse(gpus.isEmpty(), "no OpenCL GPU");

        testGPUVectorAddition(platform, gpus.get(0).deviceId());
    }

    private List<PlatformInfo> realPlatforms() {
        var platforms = discoverPlatforms();
        assumeFalse(MockPlatform.isMockPlatform(platforms.get(0)), "no real OpenCL platform");
        return platforms;
    }

    @Test
    void testFrameworkConfigurationLogging() {
        var platform = org.lwjgl.system.Platform.get();
        var arch = org.lwjgl.system.Platform.getArchitecture();
        
        log.info("Framework configuration:");
        log.info("  Platform: {}", platform.getName());
        log.info("  Architecture: {}", arch);
        log.info("  64-bit: {}", arch == org.lwjgl.system.Platform.Architecture.X64 || 
                                 arch == org.lwjgl.system.Platform.Architecture.ARM64);
        log.info("  ARM architecture: {}", arch == org.lwjgl.system.Platform.Architecture.ARM64 || 
                                           arch == org.lwjgl.system.Platform.Architecture.ARM32);
        log.info("  Headless AWT: {}", System.getProperty("java.awt.headless", "false"));
        
        if (platform == org.lwjgl.system.Platform.MACOSX) {
            var jvmOptions = System.getProperty("java.vm.options", "");
            log.info("  macOS StartOnFirstThread support: {}", jvmOptions.contains("-XstartOnFirstThread"));
        }
        
        boolean is64Bit = arch == org.lwjgl.system.Platform.Architecture.X64 || 
                         arch == org.lwjgl.system.Platform.Architecture.ARM64;
        assertTrue(is64Bit, "Framework requires 64-bit architecture");
        assertEquals("true", System.getProperty("java.awt.headless"), "Should be running in headless mode");
    }
}
