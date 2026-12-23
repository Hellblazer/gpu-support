package com.hellblazer.luciferase.gpu.test;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static org.lwjgl.opencl.CL10.CL_DEVICE_TYPE_ALL;

/**
 * Runs {@link GPUComputeHeadlessTest#testGPUVectorAddition}, which builds a program and no other test
 * calls. Skipped where there is no OpenCL.
 */
class VectorAdditionGPUTest extends CICompatibleGPUTest {

    @Test
    void vectorAdditionRunsOnTheDevice() {
        var platform = discoverPlatforms().get(0);
        assumeFalse(MockPlatform.isMockPlatform(platform), "no real OpenCL platform");
        var devices = discoverDevices(platform.platformId(), CL_DEVICE_TYPE_ALL);
        assumeFalse(devices.isEmpty(), "no OpenCL device");

        testGPUVectorAddition(platform.platformId(), devices.get(0).deviceId());
    }
}
