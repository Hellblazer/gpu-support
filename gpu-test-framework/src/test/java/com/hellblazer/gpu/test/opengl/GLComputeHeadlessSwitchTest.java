package com.hellblazer.luciferase.gpu.test.opengl;

import com.hellblazer.luciferase.resource.testing.DeviceRequirement;
import org.junit.jupiter.api.Test;
import org.opentest4j.TestAbortedException;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.fail;

/** A host with no OpenGL context: {@link GLComputeHeadlessTest} skips, or with the switch fails. Needs no device. */
class GLComputeHeadlessSwitchTest {

    private static final class NoContext extends GLComputeHeadlessTest {
        @Override
        void initializeOpenGL() {
            throw new IllegalStateException("no display");
        }
    }

    @Test
    void withTheSwitchNoContextFailsTheTestBeforeItRuns() {
        underSwitch(true, () -> assertThrows(AssertionError.class, new NoContext()::setupGL));
    }

    /** A test whose GPU part was not run has not passed. */
    @Test
    void withoutTheSwitchTheGpuPartIsASkip() {
        underSwitch(false, () -> {
            var test = new NoContext();
            assertDoesNotThrow(test::setupGL);
            assertThrows(TestAbortedException.class, () -> test.withGPU(context -> fail("there is no context")));
        });
    }

    private static void underSwitch(boolean required, Runnable body) {
        var before = System.getProperty(DeviceRequirement.PROPERTY);
        System.setProperty(DeviceRequirement.PROPERTY, Boolean.toString(required));
        try {
            body.run();
        } finally {
            if (before == null) {
                System.clearProperty(DeviceRequirement.PROPERTY);
            } else {
                System.setProperty(DeviceRequirement.PROPERTY, before);
            }
        }
    }
}
