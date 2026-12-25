package com.hellblazer.luciferase.gpu.test.opengl;

import com.hellblazer.luciferase.resource.ProgramSource;
import com.hellblazer.luciferase.resource.opengl.ShaderResource;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.lwjgl.opengl.GL;
import org.lwjgl.opengl.GL20;
import org.lwjgl.system.Platform;

import java.util.stream.IntStream;

import static com.hellblazer.luciferase.resource.testing.DeviceRequirement.assumeDevice;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.lwjgl.glfw.GLFW.*;
import static org.lwjgl.opengl.GL20.*;

/**
 * {@link ProgramSource} and {@link ShaderResource} against an OpenGL driver. Skipped where no context can be
 * made: no display, or macOS without {@code -XstartOnFirstThread}, which the {@code macos-first-thread}
 * profile adds. OpenGL 4.1 is enough, which is as far as macOS goes, so no compute shader is used.
 */
class ProgramSourceGLTest {

    private static boolean initialized;
    private static long    window;
    private static String  unavailable;

    @BeforeAll
    static void createContext() {
        unavailable = tryToCreateContext();
    }

    /** An assumption per test, so that a host without a context reports each as skipped. */
    @BeforeEach
    void requireContext() {
        assumeDevice(unavailable == null, unavailable);
    }

    /** @return why there is no context, or null when there is one */
    private static String tryToCreateContext() {
        if (Platform.get() == Platform.MACOSX
        && !"1".equals(System.getenv("JAVA_STARTED_ON_FIRST_THREAD_" + ProcessHandle.current().pid()))) {
            return "macOS needs -XstartOnFirstThread for an OpenGL context";
        }
        try {
            initialized = glfwInit();
        } catch (LinkageError | IllegalStateException e) {
            return "GLFW not available: " + e.getMessage();
        }
        if (!initialized) {
            return "GLFW does not initialize here (no display?)";
        }
        glfwDefaultWindowHints();
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
        window = glfwCreateWindow(16, 16, "ProgramSourceGLTest", 0, 0);
        if (window == 0) {
            return "no OpenGL 4.1 core context";
        }
        glfwMakeContextCurrent(window);
        GL.createCapabilities();
        return null;
    }

    @AfterAll
    static void destroyContext() {
        if (window != 0) {
            GL.setCapabilities(null);
            glfwDestroyWindow(window);
            window = 0;
        }
        if (initialized) {
            glfwTerminate();
            initialized = false;
        }
    }

    /** The multi-byte characters come before the code, so a length counted in chars would cut into it. */
    @Test
    void handsAShaderWithMultiByteCharactersToTheDriverWhole() {
        var source = "#version 410 core\n// \u2211 \u2192 \u2264 \u00b5 \u0394 \ud835\udd4f\n"
                     + "void main() { gl_Position = vec4(0.0); }\n";
        int shader = glCreateShader(GL_VERTEX_SHADER);
        try {
            ProgramSource.setGLShaderSource(shader, source);
            glCompileShader(shader);

            assertEquals(GL_TRUE, glGetShaderi(shader, GL_COMPILE_STATUS), glGetShaderInfoLog(shader));
            assertEquals(source.getBytes(UTF_8).length + 1, glGetShaderi(shader, GL_SHADER_SOURCE_LENGTH));
        } finally {
            glDeleteShader(shader);
        }
        try (var compiled = ShaderResource.Factory.createVertexShader(source, "multi-byte")) {
            assertTrue(compiled.isCompiled(), compiled.getInfoLog());
        }
    }

    @Test
    void deletesTheShaderObjectWhenTheSourceIsRefused() {
        long before = liveShaders();
        int probe = glCreateShader(GL_VERTEX_SHADER);
        assertEquals(before + 1, liveShaders(), "a live shader object is not counted, so this shows nothing");
        glDeleteShader(probe);

        var refused = assertThrows(IllegalArgumentException.class,
                                   () -> ShaderResource.Factory.createVertexShader("int x;\0", "nul"));

        assertEquals("Program source has a NUL character at index 6, where a driver would stop reading",
                     refused.getMessage());
        assertEquals(before, liveShaders(), "the shader object was left behind");
    }

    /** Shader names are small integers from 1; this counts those the driver knows as shaders. */
    private static long liveShaders() {
        return IntStream.range(1, 4096).filter(GL20::glIsShader).count();
    }
}
