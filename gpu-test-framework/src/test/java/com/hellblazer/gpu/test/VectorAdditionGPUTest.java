package com.hellblazer.luciferase.gpu.test;

import org.junit.jupiter.api.Test;

import static com.hellblazer.luciferase.resource.testing.DeviceRequirement.assumeDevice;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.lwjgl.opencl.CL10.CL_DEVICE_TYPE_ALL;

/**
 * {@link GPUComputeHeadlessTest#testGPUVectorAddition} on a real device. Skipped where there is no OpenCL,
 * and also wherever {@code CI}, {@code GITHUB_ACTIONS} or another variable {@link MockPlatform} looks for is
 * set.
 */
class VectorAdditionGPUTest extends CICompatibleGPUTest {

    /** A smoke test: the kernel is ASCII, so this passed before the source length was counted in bytes too. */
    @Test
    void vectorAdditionRunsOnTheDevice() {
        var platform = realPlatform();

        testGPUVectorAddition(platform, device(platform));
    }

    @Test
    void reportsAKernelThatDoesNotBuildAndHasALargeLog() {
        var broken = ("#warning " + "x".repeat(200) + "\n").repeat(800) + "__kernel void broken( {\n";
        var device = device(realPlatform());

        var failure = assertThrows(RuntimeException.class, () -> testGPUVectorAddition(device, broken));

        assertEquals("OpenCL error: CL_BUILD_PROGRAM_FAILURE (0xFFFFFFF5)", failure.getMessage());
    }

    /** An error from the device query is not "no device", which the callers skip on. */
    @Test
    void aDeviceQueryThatFailsIsNotAnEmptyList() {
        var platform = realPlatform();

        var failure = assertThrows(RuntimeException.class, () -> discoverDevices(platform, 0L));

        // which error depends on the driver: Apple answers CL_INVALID_VALUE, the specification CL_INVALID_DEVICE_TYPE
        assertTrue(failure.getMessage().startsWith("OpenCL error: CL_INVALID_"), failure.getMessage());
    }

    private long realPlatform() {
        return realPlatforms().get(0).platformId();
    }

    private long device(long platform) {
        var devices = discoverDevices(platform, CL_DEVICE_TYPE_ALL);
        assumeDevice(!devices.isEmpty(), "no OpenCL device");
        return devices.get(0).deviceId();
    }
}
