package com.hellblazer.luciferase.gpu.test.opencl;

import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Pattern;

import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * No module hands OpenCL a source length of its own: every call uses LWJGL's CharSequence form, which
 * encodes the source and counts its bytes. ESVODataStructures.BufferUtils.createProgram is the one
 * exception; it passes the native call as a method reference and {@link ESVOProgramSourceTest} covers it.
 */
class ProgramSourceLengthGuardTest {

    // split so that this file does not match itself
    private static final Pattern CALL = Pattern.compile("\\bn?clCreateProgramWith" + "Source\\s*\\(");

    @Test
    void everyProgramSourceCallLetsLwjglCountTheBytes() throws IOException {
        var root = Path.of("").toAbsolutePath().getParent();
        var sources = new ArrayList<Path>();
        for (var module : List.of("resource", "gpu-test-framework", "resource-lifecycle-testing")) {
            try (var files = Files.walk(root.resolve(module).resolve("src"))) {
                files.filter(f -> f.toString().endsWith(".java")).forEach(sources::add);
            }
        }

        int calls = 0;
        var ownLength = new ArrayList<String>();
        for (var file : sources) {
            var text = Files.readString(file, UTF_8);
            var matcher = CALL.matcher(text);
            while (matcher.find()) {
                calls++;
                if (arguments(text, matcher.end()) != 3) {
                    var line = text.substring(0, matcher.start()).split("\n", -1).length;
                    ownLength.add(root.relativize(file) + ":" + line);
                }
            }
        }

        assertTrue(calls >= 5, "expected to examine at least 5 calls, found " + calls);
        assertEquals(List.of(), ownLength, "calls that pass their own source length");
    }

    /** The number of arguments of the call whose opening parenthesis ends just before {@code from}. */
    private static int arguments(String text, int from) {
        int depth = 0;
        int count = 1;
        for (int i = from; i < text.length(); i++) {
            char c = text.charAt(i);
            if (c == '(') {
                depth++;
            } else if (c == ')') {
                if (depth == 0) {
                    return count;
                }
                depth--;
            } else if (c == ',' && depth == 0) {
                count++;
            }
        }
        throw new IllegalStateException("unclosed call");
    }
}
