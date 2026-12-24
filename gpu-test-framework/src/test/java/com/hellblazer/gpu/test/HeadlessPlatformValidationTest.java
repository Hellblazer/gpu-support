package com.hellblazer.luciferase.gpu.test;

import org.lwjgl.system.*;
import org.lwjgl.opencl.*;
import org.lwjgl.PointerBuffer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.DisabledIfEnvironmentVariable;

import java.nio.ByteBuffer;
import java.nio.IntBuffer;

import static com.hellblazer.luciferase.resource.testing.DeviceRequirement.assumeDevice;
import static org.lwjgl.opencl.CL11.*;
import static org.lwjgl.system.MemoryStack.*;
import static org.lwjgl.system.MemoryUtil.*;
import static org.junit.jupiter.api.Assertions.*;

/**
 * Self-contained test to validate headless operation capability on the current platform.
 * Run this FIRST before implementing any headless testing framework.
 *
 * Based on LWJGL's headless testing patterns adapted for JUnit 5.
 */
@DisabledIfEnvironmentVariable(named = "CI", matches = "true", disabledReason = "OpenCL not available in CI")
class HeadlessPlatformValidationTest extends CICompatibleGPUTest {
    
    @Test
    void validateHeadlessPlatformCapability() {
        System.out.println("=== LWJGL Headless Platform Validation ===");
        
        // 1. Platform Detection
        Platform platform = Platform.get();
        Platform.Architecture arch = Platform.getArchitecture();
        
        System.out.printf("Platform: %s (%s)%n", platform.getName(), platform);
        boolean is64Bit = (arch == Platform.Architecture.X64 || arch == Platform.Architecture.ARM64);
        System.out.printf("Architecture: %s (64-bit: %s)%n", arch, is64Bit);
        
        // 2. Headless Environment Check
        System.out.printf("AWT Headless: %s%n", System.getProperty("java.awt.headless", "false"));
        System.out.printf("Display: %s%n", System.getenv("DISPLAY"));
        
        // 3. Memory Management Test
        validateMemoryOperations();
        
        // 4. Native Library Loading Test
        validateNativeLibraryAccess();
        
        // 5. Platform-Specific Validation
        validatePlatformSpecificCapabilities(platform, arch);
        
        System.out.println("✅ Headless platform validation PASSED - Framework safe to use!");
    }
    
    private void validateMemoryOperations() {
        System.out.println("\n--- Memory Operations Test ---");
        
        // Test stack allocation
        try (MemoryStack stack = stackPush()) {
            long before = stack.getPointer();
            ByteBuffer buffer = stack.malloc(1024);
            assertNotNull(buffer);
            assertEquals(1024, buffer.capacity());
            
            // Test buffer operations
            buffer.putInt(0, 0x12345678);
            assertEquals(0x12345678, buffer.getInt(0));
            
            long after = stack.getPointer();
            assertTrue(before > after, "Stack should have allocated memory");
            
            System.out.println("  ✅ Stack allocation works");
        }
        
        // Test direct allocation
        ByteBuffer direct = memAlloc(256);
        try {
            assertNotNull(direct);
            assertEquals(256, direct.capacity());
            direct.putLong(0, 0x123456789ABCDEFL);
            assertEquals(0x123456789ABCDEFL, direct.getLong(0));
            System.out.println("  ✅ Direct allocation works");
        } finally {
            memFree(direct);
        }
    }
    
    private void validateNativeLibraryAccess() {
        System.out.println("\n--- Native Library Access Test ---");
        
        // Test core LWJGL functionality
        try {
            // This should work on all platforms without display
            String version = org.lwjgl.Version.getVersion();
            assertNotNull(version);
            System.out.printf("  ✅ LWJGL Core accessible: %s%n", version);
        } catch (Exception e) {
            fail("Core LWJGL functionality failed: " + e.getMessage());
        }
    }
    
    private void validatePlatformSpecificCapabilities(Platform platform, Platform.Architecture arch) {
        System.out.printf("%n--- Platform-Specific Validation (%s/%s) ---%n", platform, arch);
        
        // Check for known ARM64 limitations
        if (arch == Platform.Architecture.ARM64 || arch == Platform.Architecture.ARM32) {
            System.out.println("  ⚠️  ARM architecture detected - JVM stack tests may be unstable");
            System.out.println("     This affects only stress tests, not library functionality");
        }
        
        // macOS specific checks
        if (platform == Platform.MACOSX) {
            String jvmOptions = System.getProperty("java.vm.options", "");
            boolean hasStartOnFirstThread = jvmOptions.contains("-XstartOnFirstThread");
            
            System.out.printf("  -XstartOnFirstThread: %s%n", hasStartOnFirstThread ? "YES" : "NO");
            
            if (hasStartOnFirstThread) {
                System.out.println("     ✅ Suitable for GLFW/windowing tests");
            } else {
                System.out.println("     ✅ Suitable for headless tests (OpenCL, Vulkan, etc.)");
                System.out.println("     ⚠️  GLFW tests will require -XstartOnFirstThread");
            }
        }
        
        // Test OpenCL as representative headless library
        validateOpenCLHeadless();
    }

    /**
     * The base class has loaded OpenCL for this test (and made the test an assumption failure if it could
     * not), and unloads it afterwards: LWJGL refuses a second {@code CL.create()}.
     */
    private void validateOpenCLHeadless() {
        System.out.println("\n--- OpenCL Headless Test ---");

        try (MemoryStack stack = stackPush()) {
            IntBuffer pi = stack.mallocInt(1);
            int result = clGetPlatformIDs(null, pi);
            assumeDevice(result != CL_PLATFORM_NOT_FOUND_KHR && (result != CL_SUCCESS || pi.get(0) > 0),
                       "no OpenCL platform");
            checkCLErrorLocal(result);
            System.out.printf("  ✅ OpenCL platforms available: %d%n", pi.get(0));

            PointerBuffer platforms = stack.mallocPointer(1);
            checkCLErrorLocal(clGetPlatformIDs(platforms, (IntBuffer) null));

            result = clGetDeviceIDs(platforms.get(0), CL_DEVICE_TYPE_ALL, null, pi);
            assumeDevice(result != CL_DEVICE_NOT_FOUND, "no OpenCL device");
            checkCLErrorLocal(result);
            assertTrue(pi.get(0) > 0, "a platform that reports no device and no error");
            System.out.printf("  ✅ Total OpenCL devices: %d%n", pi.get(0));
        }
    }

    private static final int CL_PLATFORM_NOT_FOUND_KHR = -1001;

    private static void checkCLErrorLocal(int errcode) {
        if (errcode != CL_SUCCESS) {
            throw new RuntimeException("OpenCL error: " + errcode);
        }
    }
}
