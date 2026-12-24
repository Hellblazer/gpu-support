package com.hellblazer.luciferase.resource;

import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.MatchResult;
import java.util.regex.Pattern;

import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Only {@link ProgramSource} may name the calls that hand a program's source to OpenCL or OpenGL.
 *
 * <p>A scan of the {@code .java} files under {@code src} of every module the root pom lists, comments and string
 * literals removed. It flags the identifiers {@code clCreateProgramWithSource}, {@code glShaderSource} (also
 * {@code ARB}), {@code glCreateShaderProgramv} (also {@code EXT}), {@code glCreateShaderProgramEXT} and
 * {@code glNamedStringARB}, with or without the {@code n} prefix, however they are used: a call, a method
 * reference, a static import. It does not look at arguments.
 *
 * <p>It cannot see a call made by reflection or through a function address under another name, source that a
 * dependency hands over itself (bgfx shaders, for one), code generated during the build, or unicode escapes in an
 * identifier. What ProgramSource hands over is checked by ProgramSourceTest, not here.
 */
class ProgramSourceCallSitesTest {

    private static final Pattern SOURCE_CALL = Pattern.compile(
    "\\bn?(clCreateProgramWithSource|glShaderSource(ARB)?|glCreateShaderProgram(v(EXT)?|EXT)|glNamedStringARB)\\b");

    // text blocks, strings, character literals, line and block comments, whichever starts first
    private static final Pattern NOT_CODE = Pattern.compile(
    "(?s)\"\"\".*?\"\"\"|\"[^\"\\\\\n]*+(?:\\\\.[^\"\\\\\n]*+)*+\"|'(?:\\\\[^\n']++|[^'\\\\\n])'"
    + "|//[^\n]*+|/\\*.*?\\*/");

    private static final Pattern MODULE = Pattern.compile("<module>([^<]+)</module>");

    private static final String HELPER = "resource/src/main/java/com/hellblazer/luciferase/resource/ProgramSource.java";

    @Test
    void onlyProgramSourceNamesTheSourceCalls() throws IOException {
        var root = Path.of("").toAbsolutePath().getParent();
        var modules = MODULE.matcher(Files.readString(root.resolve("pom.xml"), UTF_8))
                            .results()
                            .map(m -> m.group(1).trim())
                            .toList();
        assertFalse(modules.isEmpty(), "no modules in the root pom");

        var flagged = new ArrayList<String>();
        var helperCalls = 0;
        for (var module : modules) {
            try (var files = Files.walk(root.resolve(module).resolve("src"))) {
                var sources = files.filter(f -> f.toString().endsWith(".java")).toList();
                assertFalse(sources.isEmpty(), "no sources scanned in " + module);
                for (var file : sources) {
                    var name = root.relativize(file).toString().replace('\\', '/');
                    var lines = flagged(Files.readString(file, UTF_8));
                    if (name.equals(HELPER)) {
                        helperCalls = lines.size();
                    } else {
                        lines.forEach(line -> flagged.add(name + ":" + line));
                    }
                }
            }
        }

        assertEquals(List.of(), flagged, "hand the source to ProgramSource instead");
        // the scan sees the two real calls, so an empty list above means something
        assertTrue(helperCalls >= 2, "the calls in " + HELPER + " were not seen: " + helperCalls);
    }

    @Test
    void flagsAMethodReferenceHandedACharCount() {
        assertFlags("""
            lengths = stack.pointers(source.length());
            createProgram(context, source, errcode, CL10::clCreateProgramWithSource);
            """);
    }

    @Test
    void flagsAGlShaderSourceWithItsOwnLengths() {
        assertFlags("glShaderSource(shader, strings, new int[] { source.length() });");
    }

    @Test
    void flagsLwjglsOwnEncodingForms() {
        assertFlags("clCreateProgramWithSource(context, source, errcode);");
        assertFlags("GL45.glShaderSource(shader, source);");
    }

    @Test
    void flagsTheNativeAndExtensionForms() {
        assertFlags("nclCreateProgramWithSource(context, 1, strings, lengths, errcode);");
        assertFlags("ARBShaderObjects.glShaderSourceARB(shader, source);");
        assertFlags("glCreateShaderProgramv(GL_COMPUTE_SHADER, source);");
    }

    @Test
    void flagsTheIncludeAndSeparateShaderForms() {
        assertFlags("glNamedStringARB(GL_SHADER_INCLUDE_ARB, name, source);");
        assertFlags("glCreateShaderProgramEXT(GL_COMPUTE_SHADER, source);");
        assertFlags("nglNamedStringARB(type, nameLength, name, sourceLength, source);");
    }

    @Test
    void flagsACallAfterACommentOrAStringThatOpensOne() {
        assertEquals(List.of(3), flagged("""
            /* why */
            var url = "http://example.invalid/*";
            glShaderSource(shader, source);
            """));
    }

    @Test
    void acceptsTheHelperCommentsAndStrings() {
        assertAccepts("""
            // clCreateProgramWithSource(context, source, errcode)
            /* GL20.glShaderSource(shader, source) */
            checkError(code, "clCreateProgramWithSource");
            ProgramSource.createCLProgram(context, source, errcode);
            ProgramSource.setGLShaderSource(shader, source);
            """);
    }

    private static void assertFlags(String code) {
        assertFalse(flagged(code).isEmpty(), "not flagged:\n" + code);
    }

    private static void assertAccepts(String code) {
        assertEquals(List.of(), flagged(code), "flagged:\n" + code);
    }

    /** The line numbers in {@code text} that name one of the calls in code. */
    private static List<Integer> flagged(String text) {
        var code = NOT_CODE.matcher(text).replaceAll(ProgramSourceCallSitesTest::keepLines);
        return SOURCE_CALL.matcher(code)
                          .results()
                          .map(m -> (int) code.substring(0, m.start()).chars().filter(c -> c == '\n').count() + 1)
                          .toList();
    }

    private static String keepLines(MatchResult removed) {
        return " " + "\n".repeat((int) removed.group().chars().filter(c -> c == '\n').count());
    }
}
