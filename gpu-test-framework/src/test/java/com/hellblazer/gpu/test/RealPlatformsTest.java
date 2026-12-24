package com.hellblazer.luciferase.gpu.test;

import org.junit.jupiter.api.Test;
import org.opentest4j.TestAbortedException;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * {@code discoverPlatforms()} answers a discovery that throws with the mock platform. A test that needs real
 * platforms must fail then, not skip. Needs no device.
 */
class RealPlatformsTest {

    /** A host where OpenCL says it has {@code count} platforms and discovery comes back with the mock. */
    private static GPUComputeHeadlessTest discoveryBroken(int count, boolean mockRequested) {
        return new GPUComputeHeadlessTest() {
            @Override
            boolean mockRequested() {
                return mockRequested;
            }

            @Override
            int platformCount() {
                return count;
            }

            @Override
            protected List<PlatformInfo> discoverPlatforms() {
                return MockPlatform.getMockPlatforms();
            }
        };
    }

    @Test
    void aBrokenDiscoveryFails() {
        var host = discoveryBroken(1, false);

        var failure = assertThrows(Throwable.class, host::realPlatforms);

        assertEquals(org.opentest4j.AssertionFailedError.class, failure.getClass(), failure.toString());
    }

    @Test
    void aHostWithoutPlatformsSkips() {
        if (Boolean.getBoolean("gpu.test.required")) {
            return; // the switch makes this a failure, which DeviceRequirementTest covers
        }
        assertThrows(TestAbortedException.class, discoveryBroken(0, false)::realPlatforms);
        assertThrows(TestAbortedException.class, discoveryBroken(1, true)::realPlatforms);
    }
}
