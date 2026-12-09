//! M4: the real chat templates of the GGUF models render with minijinja.

use eliezer_llamacpp::template::{ChatTemplate, RenderOptions, TemplateError};
use serde_json::{Value, json};

const QWEN_CODER: &str =
    include_str!("../fixtures/chat_templates/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.jinja");
const QWEN_38: &str = include_str!("../fixtures/chat_templates/Qwen3.8-27B-Q4_K_M.jinja");
const GPT_OSS: &str = include_str!("../fixtures/chat_templates/gpt-oss-20b-MXFP4.jinja");
const GEMMA_4: &str = include_str!("../fixtures/chat_templates/gemma-4-26B-A4B-it-Q4_K_M.jinja");
const MISTRAL: &str =
    include_str!("../fixtures/chat_templates/Mistral-7B-Instruct-v0.3-Q4_K_M.jinja");
const OLMOCR: &str = include_str!("../fixtures/chat_templates/olmOCR-2-7B-1025-Q4_K_M.jinja");
/// From llama.cpp `models/templates/Qwen4-35B-A3B.jinja` (read 2026-12-09); it uses `{% generation %}`.
const QWEN_4: &str = include_str!("../fixtures/chat_templates/Qwen4-35B-A3B.jinja");

fn compile(source: &str) -> ChatTemplate {
    ChatTemplate::new(source, "<bos>", "<eos>").expect("template compiles")
}

fn options<'a>(messages: &'a [Value]) -> RenderOptions<'a> {
    RenderOptions {
        messages,
        tools: None,
        add_generation_prompt: true,
        enable_thinking: None,
        reasoning_effort: None,
    }
}

fn simple_conversation() -> Vec<Value> {
    vec![
        json!({"role": "system", "content": "Be brief."}),
        json!({"role": "user", "content": "Hello there"}),
    ]
}

fn tools() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Returns the weather <now> & here.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "days": {"type": "integer", "description": "Forecast days"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                },
                "required": ["city"]
            }
        }
    }])
}

fn tool_conversation() -> Vec<Value> {
    vec![
        json!({"role": "system", "content": "Use tools."}),
        json!({"role": "user", "content": [{"type": "text", "text": "Weather in Paris?"}]}),
        json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": "call_0",
                "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\",\"days\":3}"}
            }]
        }),
        json!({"role": "tool", "tool_call_id": "call_0", "content": "Sunny, 21 degrees"}),
    ]
}

#[test]
fn all_fixtures_compile() {
    for source in [QWEN_CODER, QWEN_38, GPT_OSS, GEMMA_4, MISTRAL, OLMOCR] {
        compile(source);
    }
}

#[test]
fn broken_source_is_a_compile_error() {
    let error = ChatTemplate::new("{% if %}", "", "")
        .err()
        .expect("must fail");
    assert!(matches!(error, TemplateError::Compile(_)), "{error}");
}

#[test]
fn every_fixture_passes_the_load_check() {
    for source in [
        QWEN_CODER, QWEN_38, GPT_OSS, GEMMA_4, MISTRAL, OLMOCR, QWEN_4,
    ] {
        compile(source).check().expect("a usable template");
    }
}

#[test]
fn a_template_that_compiles_but_never_renders_fails_the_load_check() {
    // An unknown filter is found only when the template renders.
    let template = compile("{{ messages | no_such_filter }}");
    assert!(template.check().is_err());
    let template = compile("{{ raise_exception('never') }}");
    assert!(template.check().is_err());
}

#[test]
fn generation_prompts_carry_the_assistant_opener() {
    let messages = simple_conversation();
    let user_only = &messages[1..];

    let prompt = compile(QWEN_CODER)
        .render(&options(&messages))
        .expect("render");
    assert!(
        prompt.starts_with("<|im_start|>system\nBe brief.<|im_end|>\n"),
        "{prompt}"
    );
    assert!(prompt.contains("<|im_start|>user\nHello there<|im_end|>\n"));
    assert!(prompt.ends_with("<|im_start|>assistant\n"));

    let prompt = compile(QWEN_38)
        .render(&options(&messages))
        .expect("render");
    assert!(
        prompt.ends_with("<|im_start|>assistant\n<think>\n"),
        "{prompt}"
    );

    let prompt = compile(GPT_OSS)
        .render(&options(&messages))
        .expect("render");
    assert!(
        prompt.starts_with("<|start|>system<|message|>You are ChatGPT"),
        "{prompt}"
    );
    assert!(prompt.contains("<|start|>developer<|message|># Instructions\n\nBe brief.<|end|>"));
    assert!(prompt.contains("<|start|>user<|message|>Hello there<|end|>"));
    assert!(prompt.ends_with("<|start|>assistant"));
    assert!(
        prompt.contains("Current date: 20"),
        "strftime_now must work: {prompt}"
    );

    let prompt = compile(GEMMA_4)
        .render(&options(&messages))
        .expect("render");
    assert!(
        prompt.starts_with("<bos><|turn>system\nBe brief.<turn|>\n"),
        "{prompt}"
    );
    assert!(prompt.contains("<|turn>user\nHello there<turn|>\n"));
    assert!(
        prompt.ends_with("<|turn>model\n<|channel>thought\n<channel|>"),
        "{prompt}"
    );

    let prompt = compile(MISTRAL)
        .render(&options(user_only))
        .expect("render");
    assert_eq!(prompt, "<bos>[INST] Hello there [/INST]");

    let prompt = compile(OLMOCR).render(&options(&messages)).expect("render");
    assert!(
        prompt.starts_with("<|im_start|>system\nBe brief.<|im_end|>\n"),
        "{prompt}"
    );
    assert!(prompt.ends_with("<|im_start|>assistant\n"));
}

#[test]
fn tool_capable_templates_render_definitions_and_tool_turns() {
    let tools = tools();
    let conversation = tool_conversation();
    for (name, source) in [
        ("qwen-coder", QWEN_CODER),
        ("qwen3.8", QWEN_38),
        ("gpt-oss", GPT_OSS),
        ("gemma-4", GEMMA_4),
    ] {
        let template = compile(source);
        assert!(template.supports_tools(), "{name}");
        let mut opts = options(&conversation);
        opts.tools = Some(&tools);
        let prompt = template
            .render(&opts)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(prompt.contains("get_weather"), "{name}: {prompt}");
        assert!(prompt.contains("Sunny, 21 degrees"), "{name}: {prompt}");
        // Without a definition list the same conversation still renders.
        template
            .render(&options(&conversation))
            .unwrap_or_else(|e| panic!("{name} without tools: {e}"));
    }
}

#[test]
fn tool_calls_are_printed_the_way_each_model_was_trained() {
    let tools = tools();
    let conversation = tool_conversation();
    let render = |source: &str| {
        let mut opts = options(&conversation);
        opts.tools = Some(&tools);
        compile(source).render(&opts).expect("render")
    };

    let prompt = render(QWEN_CODER);
    assert!(prompt.contains(
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>"
    ), "{prompt}");
    assert!(prompt.contains("<tool_response>\nSunny, 21 degrees\n</tool_response>"));

    let prompt = render(QWEN_38);
    assert!(prompt.contains(
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>"
    ), "{prompt}");
    // tojson keeps Python spacing and does not escape HTML characters.
    assert!(
        prompt.contains("\"description\": \"Returns the weather <now> & here.\""),
        "{prompt}"
    );

    let prompt = render(GPT_OSS);
    assert!(prompt.contains(
        "<|start|>assistant to=functions.get_weather<|channel|>commentary json<|message|>{\"city\": \"Paris\", \"days\": 3}<|call|>"
    ), "{prompt}");
    assert!(prompt.contains(
        "<|start|>functions.get_weather to=assistant<|channel|>commentary<|message|>\"Sunny, 21 degrees\"<|end|>"
    ));
    assert!(prompt.contains("type get_weather = (_: {"));

    let prompt = render(GEMMA_4);
    assert!(
        prompt.contains("<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,days:3}<tool_call|>"),
        "{prompt}"
    );
    assert!(prompt.contains(
        "<|tool_response>response:get_weather{value:<|\"|>Sunny, 21 degrees<|\"|>}<tool_response|>"
    ));
    assert!(prompt.contains("<|tool>declaration:get_weather{"));
}

#[test]
fn thinking_switch_changes_qwen_and_gemma_prompts() {
    let messages = simple_conversation();
    for (name, source) in [("qwen3.8", QWEN_38), ("gemma-4", GEMMA_4)] {
        let template = compile(source);
        let mut on = options(&messages);
        on.enable_thinking = Some(true);
        let mut off = options(&messages);
        off.enable_thinking = Some(false);
        let (on, off) = (
            template.render(&on).expect("on"),
            template.render(&off).expect("off"),
        );
        assert_ne!(on, off, "{name}");
    }
    let mut on = options(&messages);
    on.enable_thinking = Some(true);
    let mut off = options(&messages);
    off.enable_thinking = Some(false);
    let template = compile(QWEN_38);
    assert!(template.render(&on).unwrap().ends_with("<think>\n"));
    assert!(
        template
            .render(&off)
            .unwrap()
            .ends_with("<think>\n\n</think>\n\n")
    );
    let template = compile(GEMMA_4);
    assert!(template.render(&on).unwrap().contains("<|think|>"));
    assert!(!template.render(&off).unwrap().contains("<|think|>"));
}

#[test]
fn reasoning_effort_changes_gpt_oss_prompt() {
    let messages = simple_conversation();
    let template = compile(GPT_OSS);
    let mut low = options(&messages);
    low.reasoning_effort = Some("low");
    let mut high = options(&messages);
    high.reasoning_effort = Some("high");
    let (low, high) = (
        template.render(&low).unwrap(),
        template.render(&high).unwrap(),
    );
    assert!(low.contains("Reasoning: low"));
    assert!(high.contains("Reasoning: high"));
    assert_ne!(low, high);
    // Qwen3.8 also reacts to the effort and rejects values it does not know.
    let template = compile(QWEN_38);
    let mut bad = options(&messages);
    bad.reasoning_effort = Some("extreme");
    assert!(matches!(
        template.render(&bad),
        Err(TemplateError::Raised(_))
    ));
}

#[test]
fn simple_templates_ignore_tools() {
    let tools = tools();
    let messages = vec![json!({"role": "user", "content": "Hi"})];
    for source in [MISTRAL, OLMOCR] {
        let template = compile(source);
        assert!(!template.supports_tools());
        let mut opts = options(&messages);
        opts.tools = Some(&tools);
        let with = template.render(&opts).expect("render with tools");
        let without = template.render(&options(&messages)).expect("render");
        assert_eq!(with, without);
    }
}

#[test]
fn raise_exception_surfaces_with_its_message() {
    let template = ChatTemplate::new(
        "{% if messages|length > 1 %}{{ raise_exception('only one message, please') }}{% endif %}ok",
        "",
        "",
    )
    .expect("compile");
    let one = [json!({"role": "user", "content": "a"})];
    assert_eq!(template.render(&options(&one)).expect("render"), "ok");
    let two = [one[0].clone(), one[0].clone()];
    match template.render(&options(&two)) {
        Err(TemplateError::Raised(message)) => assert_eq!(message, "only one message, please"),
        other => panic!("unexpected result: {other:?}"),
    }
    // Real templates: Mistral rejects a system role.
    let mistral = compile(MISTRAL);
    let error = mistral
        .render(&options(&simple_conversation()))
        .expect_err("must fail");
    assert!(
        error
            .to_string()
            .contains("Conversation roles must alternate"),
        "{error}"
    );
}

#[test]
fn undefined_variables_stay_undefined() {
    let template = ChatTemplate::new(
        "{{ 'defined' if enable_thinking is defined else 'undefined' }}/{{ 'defined' if tools is defined else 'undefined' }}",
        "",
        "",
    )
    .expect("compile");
    let messages = [];
    assert_eq!(
        template.render(&options(&messages)).unwrap(),
        "undefined/undefined"
    );
    let mut opts = options(&messages);
    opts.enable_thinking = Some(false);
    assert_eq!(template.render(&opts).unwrap(), "defined/undefined");
}

#[test]
fn a_template_without_a_system_role_gets_the_system_prompt_in_the_first_user_message() {
    let mistral = compile(MISTRAL);
    let messages = vec![
        json!({"role": "system", "content": "Be brief."}),
        json!({"role": "user", "content": "Hello there"}),
    ];
    // the template itself refuses the system role ...
    assert!(matches!(
        mistral.render(&options(&messages)),
        Err(TemplateError::Raised(_))
    ));
    // ... the lenient rendering moves the text into the user message
    assert_eq!(
        mistral.render_lenient(&options(&messages)).unwrap(),
        "<bos>[INST] Be brief.\n\nHello there [/INST]"
    );
    // a longer conversation keeps its turns, several system messages are joined
    let longer = vec![
        json!({"role": "system", "content": "Be brief."}),
        json!({"role": "system", "content": "Answer in German."}),
        json!({"role": "user", "content": "Hi"}),
        json!({"role": "assistant", "content": "Hallo!"}),
        json!({"role": "user", "content": "Wie geht's?"}),
    ];
    assert_eq!(
        mistral.render_lenient(&options(&longer)).unwrap(),
        "<bos>[INST] Be brief.\n\nAnswer in German.\n\nHi [/INST]Hallo!<eos>[INST] Wie geht's? [/INST]"
    );
    // only a system message: it becomes the user message
    let only = vec![json!({"role": "system", "content": "Say hi."})];
    assert_eq!(
        mistral.render_lenient(&options(&only)).unwrap(),
        "<bos>[INST] Say hi. [/INST]"
    );
    // a content list keeps its parts
    let parts = vec![
        json!({"role": "system", "content": "Be brief."}),
        json!({"role": "user", "content": [{"type": "text", "text": "Hello"}]}),
    ];
    let merged = eliezer_llamacpp::template::merge_system_into_user(&parts).unwrap();
    assert_eq!(merged.len(), 1);
    assert_eq!(merged[0]["content"][0]["text"], "Be brief.\n\n");
    assert_eq!(merged[0]["content"][1]["text"], "Hello");
    // templates with a system role are not touched, and without a system message nothing is merged
    let qwen = compile(QWEN_CODER);
    assert_eq!(
        qwen.render_lenient(&options(&messages)).unwrap(),
        qwen.render(&options(&messages)).unwrap()
    );
    assert!(eliezer_llamacpp::template::merge_system_into_user(&messages[1..]).is_none());
}

#[test]
fn histories_that_strict_templates_refuse_are_reshaped() {
    let mistral = compile(MISTRAL);
    let u = |t: &str| json!({"role": "user", "content": t});
    let a = |t: &str| json!({"role": "assistant", "content": t});
    let s = |t: &str| json!({"role": "system", "content": t});
    let render = |messages: Vec<Value>| mistral.render_lenient(&options(&messages)).unwrap();
    // the same role twice in a row: joined by a blank line
    assert_eq!(render(vec![u("a"), u("b")]), "<bos>[INST] a\n\nb [/INST]");
    assert_eq!(
        render(vec![s("x"), u("a"), u("b")]),
        "<bos>[INST] x\n\na\n\nb [/INST]"
    );
    assert_eq!(
        render(vec![u("a"), a("b"), a("c"), u("d")]),
        "<bos>[INST] a [/INST]b\n\nc<eos>[INST] d [/INST]"
    );
    // an assistant turn first gets an empty user turn in front
    assert_eq!(
        render(vec![a("hello"), u("hi")]),
        "<bos>[INST]  [/INST]hello<eos>[INST] hi [/INST]"
    );
    assert_eq!(
        render(vec![s("x"), a("hello"), u("hi")]),
        "<bos>[INST] x [/INST]hello<eos>[INST] hi [/INST]"
    );
    // a system message after a user turn joins the first user turn
    assert_eq!(
        render(vec![u("hi"), s("x"), u("again")]),
        "<bos>[INST] x\n\nhi\n\nagain [/INST]"
    );
    // only system text and an assistant turn: the text opens the conversation as a user turn
    assert_eq!(
        render(vec![s("x"), a("hello")]),
        "<bos>[INST] x [/INST]hello<eos>"
    );
    // a tool turn becomes plain text
    let tool = vec![
        u("hi"),
        json!({"role": "assistant", "content": null, "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": "f", "arguments": "{\"x\":1}"}}]}),
        json!({"role": "tool", "tool_call_id": "1", "content": "42"}),
        u("and?"),
    ];
    assert_eq!(
        render(tool),
        "<bos>[INST] hi [/INST][tool call] f({\"x\":1})<eos>[INST] [tool result] 42\n\nand? [/INST]"
    );
    // what already works is not touched
    assert_eq!(
        render(vec![u("a"), a("b"), u("c")]),
        "<bos>[INST] a [/INST]b<eos>[INST] c [/INST]"
    );
}

#[test]
fn qwen4_template_with_generation_blocks_renders() {
    let template = compile(QWEN_4);
    let messages = vec![
        json!({"role": "user", "content": "Hello there"}),
        json!({"role": "assistant", "content": "Hi."}),
        json!({"role": "user", "content": "And now?"}),
    ];
    let text = template.render(&options(&messages)).expect("renders");
    assert!(
        text.contains(
            "<|im_start|>assistant\n<think></think>Hi.<|im_end|>\n<|im_start|>user\nAnd now?"
        ),
        "{text}"
    );
    assert!(text.ends_with("<|im_start|>assistant\n<think>"), "{text}");
}

#[test]
fn generation_tags_keep_their_whitespace_control() {
    let template = compile(
        "{{ 'x' }}  {%- generation %}y{% endgeneration -%}  z|{% generation %}a{% endgeneration %}|{%+ generation +%}b{%+ endgeneration +%}",
    );
    let text = template.render(&options(&[])).expect("renders");
    assert_eq!(text, "xyz|a|b");
}

#[test]
fn a_generation_block_has_its_own_scope() {
    // As in transformers: a `set` inside the block does not leak out.
    let template = compile(
        "{% set v = 'outer' %}{% generation %}{% set v = 'inner' %}{{ v }}{% endgeneration %}|{{ v }}",
    );
    assert_eq!(
        template.render(&options(&[])).expect("renders"),
        "inner|outer"
    );
}

#[test]
fn templates_without_generation_tags_render_as_before() {
    // String literals and comments that look like tags are left alone.
    let source = "{# {% not a tag #}{{ '{%' ~ ' generation %}' }}{% if true %}ok{% endif %}";
    assert_eq!(
        compile(source).render(&options(&[])).expect("renders"),
        "{% generation %}ok"
    );
}

#[test]
fn an_empty_tag_is_a_compile_error_not_a_panic() {
    for source in ["{%-%}", "{%+%}", "{%%}", "{%}", "{% generation"] {
        assert!(
            matches!(
                ChatTemplate::new(source, "<bos>", "<eos>"),
                Err(TemplateError::Compile(_))
            ),
            "{source}"
        );
    }
}

#[test]
fn a_tag_like_text_in_a_comment_or_expression_hides_nothing() {
    for source in [
        "{# {% #}{% generation %}x{% endgeneration %}",
        "{{ '{%}' }}{% generation %}x{% endgeneration %}",
        "{# {%} #}{% generation %}x{% endgeneration %}",
    ] {
        let text = compile(source).render(&options(&[])).expect("renders");
        assert!(text.ends_with('x'), "{source}: {text}");
    }
}
