use llmserde_providers::convert::{FromProviderResponse, IntoProviderRequest};
use llmserde_providers::providers::openai::OpenAi;
use llmserde_providers::types::{ChatRequest, ChatResponse, Choice, Content, Message, Role};

#[test]
fn openai_request_conversion_is_one_to_one() {
    let request = ChatRequest {
        model: "gpt-4o-mini".to_owned(),
        messages: vec![Message {
            role: Role::User,
            content: Content::Text("hello".to_owned()),
            ..Message::default()
        }],
        ..ChatRequest::default()
    };

    let native = OpenAi::into_provider_request(&request).unwrap();
    assert_eq!(native.into_inner(), request);
}

#[test]
fn openai_response_conversion_is_one_to_one() {
    let mut response = ChatResponse::new(
        "gpt-4o-mini",
        vec![Choice::new(
            0,
            Message {
                role: Role::Assistant,
                content: Content::Text("hi".to_owned()),
                ..Message::default()
            },
        )],
    );
    response.id = Some("resp_1".to_owned());

    let canonical = OpenAi::from_provider_response(response.clone().into()).expect("must convert");
    assert_eq!(canonical, response);
}
