/*
Copyright 2026 The KServe Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package llmisvc

import (
	"regexp"
	"slices"
	"strings"

	corev1 "k8s.io/api/core/v1"
)

const vllmAdditionalArgsEnvVar = "VLLM_ADDITIONAL_ARGS"

type flagState int

const (
	flagUnset flagState = iota
	flagSet
	// flagUnknown marks a flag whose value the controller cannot see, such as
	// one from a Secret or a config file.
	flagUnknown
)

// maxEnvExpansions bounds references that lead to other references.
const maxEnvExpansions = 5

var envReference = regexp.MustCompile(`\$\((\w+)\)|\$\{(\w+)\}|\$(\w+)`)

// vllmFlag returns the value a container passes to vLLM for a flag. It reads
// argument lists, shell scripts and VLLM_ADDITIONAL_ARGS; the last value wins,
// as it does in vLLM.
func vllmFlag(container *corev1.Container, flag string) (string, flagState) {
	argv := slices.Concat(container.Command, container.Args)
	if strings.Contains(strings.Join(container.Command, " "), vllmAdditionalArgsEnvVar) ||
		strings.Contains(strings.Join(container.Args, " "), vllmAdditionalArgsEnvVar) {
		// Presets put the container args after VLLM_ADDITIONAL_ARGS.
		argv = slices.Concat(container.Command, additionalArgs(container), container.Args)
	}

	value, found := lastFlagValue(argv, flag)
	if found {
		expanded, ok := expandEnv(container, value)
		if !ok {
			return "", flagUnknown
		}
		return expanded, flagSet
	}

	if hidesFlags(container, argv, flag) {
		return "", flagUnknown
	}
	return "", flagUnset
}

func additionalArgs(container *corev1.Container) []string {
	for _, env := range container.Env {
		if env.Name == vllmAdditionalArgsEnvVar {
			return []string{env.Value}
		}
	}
	return nil
}

// hidesFlags reports whether a flag may be set where the controller cannot read it.
func hidesFlags(container *corev1.Container, argv []string, flag string) bool {
	if len(container.EnvFrom) > 0 {
		return true
	}
	for _, env := range container.Env {
		if env.Name == vllmAdditionalArgsEnvVar && env.ValueFrom != nil {
			return true
		}
	}
	if _, found := lastFlagValue(argv, "--config"); found {
		return true
	}

	// vLLM also takes JSON flags field by field: --kv-events-config.endpoint.
	return strings.Contains(strings.ReplaceAll(strings.Join(argv, " "), "_", "-"), flag+".")
}

func lastFlagValue(argv []string, flag string) (value string, found bool) {
	inScript := scriptFlag(flag)

	for i := 0; i < len(argv); i++ {
		name, inline, hasInline := strings.Cut(argv[i], "=")
		if strings.ReplaceAll(name, "_", "-") == flag {
			if hasInline {
				value, found = inline, true
			} else if i+1 < len(argv) {
				i++
				value, found = argv[i], true
			}
			continue
		}

		// An argument with spaces is a script: sh -c "vllm serve --flag value".
		if matches := inScript.FindAllStringSubmatch(argv[i], -1); len(matches) > 0 {
			value, found = unquote(matches[len(matches)-1][1]), true
		}
	}

	return value, found
}

// scriptFlag matches a flag and its value, quoted or not, inside a shell script.
func scriptFlag(flag string) *regexp.Regexp {
	name := strings.ReplaceAll(strings.TrimPrefix(flag, "--"), "-", "[-_]")
	return regexp.MustCompile(`(?:^|\s)--` + name + `(?:=|\s+)('[^']*'|"(?:\\.|[^"\\])*"|[^\s'"]+)`)
}

func unquote(word string) string {
	if strings.HasPrefix(word, "'") {
		return strings.Trim(word, "'")
	}
	if !strings.HasPrefix(word, `"`) {
		return word
	}
	return strings.ReplaceAll(word[1:len(word)-1], `\"`, `"`)
}

// expandEnv resolves variable references from the container env. It fails when
// a variable is not declared; one set at runtime, such as a pod IP, is empty.
func expandEnv(container *corev1.Container, value string) (string, bool) {
	values := make(map[string]string, len(container.Env))
	for _, env := range container.Env {
		values[env.Name] = env.Value
	}

	for range maxEnvExpansions {
		resolved := true
		expanded := envReference.ReplaceAllStringFunc(value, func(ref string) string {
			v, ok := values[strings.Trim(ref, "${}()")]
			resolved = resolved && ok
			return v
		})
		if !resolved {
			return "", false
		}
		if expanded == value {
			return value, true
		}
		value = expanded
	}

	return "", false
}
